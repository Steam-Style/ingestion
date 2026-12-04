"""
Handles ingestion of Steam item data, including image processing and vector database management.
"""
import logging
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import requests
from PIL import Image
from qdrant_client import QdrantClient, models
from steam_style_embeddings import ColorEmbedder

from config import settings
from utils import (
    download_image,
    get_video_frames,
    has_transparent_pixels,
    is_animated,
    read_animation,
)
from utils.models import get_image_embeddings, is_model_ready
from utils.steam_fetcher import SteamFetcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)
heartbeat_file = Path("/tmp/heartbeat")
MIN_LISTING_COVERAGE = 0.99
AVAILABILITY_BATCH_SIZE = 1000
GAME_PROFILE_CLASS = 8
SALE_APP_TYPE = "Config"

PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType | models.TextIndexParams] = {
    "timestamps.created_at": models.PayloadSchemaType.DATETIME,
    "timestamps.updated_at": models.PayloadSchemaType.DATETIME,
    "timestamps.added_at": models.PayloadSchemaType.DATETIME,
    "item.animated": models.PayloadSchemaType.BOOL,
    "item.transparent": models.PayloadSchemaType.BOOL,
    "item.tiled": models.PayloadSchemaType.BOOL,
    "item.available": models.PayloadSchemaType.BOOL,
    "item.sold_separately": models.PayloadSchemaType.BOOL,
    "item.id": models.PayloadSchemaType.INTEGER,
    "item.name": models.PayloadSchemaType.KEYWORD,
    "item.category": models.PayloadSchemaType.KEYWORD,
    "item.point_cost": models.PayloadSchemaType.INTEGER,
    "item.title": models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.WORD,
        lowercase=True,
        ascii_folding=True,
        phrase_matching=True,
        stopwords=models.Language.ENGLISH,
        stemmer=models.SnowballParams(type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH),
    ),
    "app.id": models.PayloadSchemaType.INTEGER,
}


class DownloadCandidate(TypedDict):
    item_id: int
    payload: dict[str, Any]
    image_url: str
    video_url: str | None


color_embedder = ColorEmbedder(
    hue_bins=settings.COLOR_HUE_BINS,
    sat_bins=settings.COLOR_SAT_BINS,
    val_bins=settings.COLOR_VAL_BINS,
    sigma_h=settings.COLOR_SIGMA_H,
    sigma_s=settings.COLOR_SIGMA_S,
    sigma_v=settings.COLOR_SIGMA_V,
    power=settings.COLOR_POWER,
)


def write_heartbeat() -> None:
    heartbeat_file.write_text(str(time.time()))


def sleep_with_heartbeat(seconds: int) -> None:
    """
    Sleeps for the given number of seconds while keeping the healthcheck heartbeat fresh.
    """
    deadline = time.monotonic() + seconds

    while (remaining := deadline - time.monotonic()) > 0:
        write_heartbeat()
        time.sleep(min(60, remaining))


def ensure_collection(client: QdrantClient) -> None:
    """
    Creates the collection and any payload indexes that do not exist yet.
    """
    if not client.collection_exists(collection_name=settings.COLLECTION_NAME):
        client.create_collection(
            collection_name=settings.COLLECTION_NAME,
            vectors_config={
                "image": models.VectorParams(
                    size=settings.IMAGE_EMBEDDING_DIM,
                    distance=models.Distance.COSINE,
                ),
                "color": models.VectorParams(
                    size=color_embedder.embedding_dimension,
                    distance=models.Distance.COSINE,
                ),
                "frames": models.VectorParams(
                    size=settings.IMAGE_EMBEDDING_DIM,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM),
                    on_disk=True,
                    quantization_config=models.ScalarQuantization(
                        scalar=models.ScalarQuantizationConfig(
                            type=models.ScalarType.INT8, always_ram=True)),
                ),
            },
        )

    payload_schema = client.get_collection(
        collection_name=settings.COLLECTION_NAME).payload_schema

    for field_name, schema in PAYLOAD_INDEXES.items():
        if field_name not in payload_schema:
            client.create_payload_index(
                collection_name=settings.COLLECTION_NAME,
                field_name=field_name,
                field_schema=schema,
                wait=True,
            )


def has_frames_vector(client: QdrantClient) -> bool:
    """
    Checks whether the collection stores the frames of animated items. Collections made before frames were added
    don't, and keep getting a single image vector per item until they are recreated.
    """
    vectors = client.get_collection(collection_name=settings.COLLECTION_NAME).config.params.vectors
    return isinstance(vectors, dict) and "frames" in vectors


def get_video_url(assets: dict[str, Any] | None) -> str | None:
    """
    Picks the video to take frames from, preferring the small versions since frames are embedded at a small size.
    """
    videos = (assets or {}).get("videos") or {}

    for size in ("small", "large"):
        for video_format in ("webm", "mp4"):
            url = (videos.get(video_format) or {}).get(size)
            if url:
                return url

    return None


def scroll_points(
    client: QdrantClient,
    scroll_filter: models.Filter | None = None,
    with_payload: bool | list[str] = False,
    collection_name: str = settings.COLLECTION_NAME,
) -> Iterator[models.Record]:
    """
    Iterates over every point in the collection that matches the filter, the items collection unless another is named.
    """
    offset: models.ExtendedPointId | None = None

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=1000,
            offset=offset,
            with_payload=with_payload,
            with_vectors=False,
        )
        yield from points

        if offset is None:
            return


def get_indexed_items(client: QdrantClient) -> tuple[dict[int, str | None], dict[int, str | None]]:
    """
    Retrieves the Steam update timestamp of every item that doesn't need indexing again, and when every stored item
    was first added, None for items stored before that was recorded.
    """
    indexed: dict[int, str | None] = {}
    added: dict[int, str | None] = {}

    for point in scroll_points(client, with_payload=["timestamps"]):
        timestamps = (point.payload or {}).get("timestamps", {})
        indexed[int(point.id)] = timestamps.get("updated_at")
        added[int(point.id)] = timestamps.get("added_at")

    missing_profiles = models.Filter(
        must=[
            models.FieldCondition(
                key="item.category",
                match=models.MatchValue(value="game profiles"),
            ),
            models.IsEmptyCondition(is_empty=models.PayloadField(key="profile")),
        ]
    )

    for point in scroll_points(client, scroll_filter=missing_profiles):
        indexed.pop(int(point.id), None)

    return indexed, added


def get_download_candidates(
    fetcher: SteamFetcher,
    definitions: list[dict[str, Any]],
    indexed: dict[int, str | None],
    separately_sold: set[int] | None = None,
    added: dict[int, str | None] | None = None,
) -> list[DownloadCandidate]:
    """
    Maps a page of item definitions and keeps the items that are new or were updated since they were indexed.
    Items are marked as sold on their own when they're in separately_sold, or always when it isn't known. With added,
    the stored items and when they were first added, items get added_at: kept from before for stored items, and now for
    items that aren't stored yet. Without it, like when backfilling old items, it's left out.
    """
    candidates: list[DownloadCandidate] = []
    now = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

    for definition in definitions:
        try:
            payload = fetcher.map_payload(definition)
            item = payload["item"]
            item_id = item["id"]
            updated_at = payload["timestamps"]["updated_at"]

            if item_id is None or updated_at is None:
                continue

            if item_id in indexed and indexed[item_id] == updated_at:
                continue

            item["sold_separately"] = separately_sold is None or item_id in separately_sold
            if added is not None:
                payload["timestamps"]["added_at"] = added.get(item_id, now)

            images = item["assets"]["images"]
            image_url = images["small"] or images["large"]

            if image_url is None:
                continue

            video_url = get_video_url(item["assets"])

            if item["category"] == "game profiles":
                payload["profile"] = fetcher.get_game_profile(definition)

                background = (payload["profile"] or {}).get("background")
                if background and background["images"]["large"]:
                    image_url = background["images"]["large"]
                    video_url = get_video_url(background)

            candidates.append(
                {
                    "item_id": item_id,
                    "payload": payload,
                    "image_url": image_url,
                    "video_url": video_url,
                }
            )
        except Exception:
            logger.exception("Error processing item %s",
                             definition.get("defid", "unknown"))

    return candidates


def embed_frames(frame_lists: list[list[Image.Image]]) -> list[list[list[float]]]:
    """
    Embeds the frames of several items in batches, and returns the vectors grouped by item again.
    """
    flat = [frame for frames in frame_lists for frame in frames]
    batch_size = max(1, settings.IMAGE_EMBEDDING_BATCH_SIZE)
    vectors = [
        vector
        for start in range(0, len(flat), batch_size)
        for vector in get_image_embeddings(flat[start:start + batch_size])
    ]

    grouped: list[list[list[float]]] = []
    position = 0

    for frames in frame_lists:
        grouped.append([vector for vector in vectors[position:position + len(frames)] if vector is not None])
        position += len(frames)

    return grouped


def build_points(
    candidates: list[DownloadCandidate],
    images: list[Image.Image | None],
    video_frames: list[list[Image.Image]],
    with_frames: bool,
) -> list[models.PointStruct]:
    """
    Computes the color and image embeddings of downloaded images and builds the points to upload. With frames, animated
    items also get a vector for each frame taken from their video or animated image, so searches match what happens
    later in the animation too. Static items get their image vector as their only frame. Colors, and item.neutral,
    how much of the item has no color, come from the image and its frames together, so an animation that starts blank
    still gets its colors. An animated image is read once, for its first frame, its frames and its transparency.
    """
    prepared: list[tuple[DownloadCandidate, Image.Image, list[float], list[Image.Image]]] = []

    for candidate, image, frames in zip(candidates, images, video_frames):
        if image is None:
            continue

        try:
            item = candidate["payload"]["item"]
            if is_animated(image):
                image, image_frames, item["transparent"] = read_animation(image, settings.FRAMES_PER_ITEM)
                item["animated"] = True
                frames = frames or image_frames
            else:
                item["transparent"] = has_transparent_pixels(image)
            color, neutral = color_embedder.images_to_embedding([image, *frames])
            color_vector = color.tolist()
            item["neutral"] = round(neutral, 3)
        except Exception:
            logger.exception("Error processing image of item %s",
                             candidate["item_id"])
            continue

        prepared.append((candidate, image, color_vector, frames if with_frames else []))

    image_vectors = get_image_embeddings([image for _, image, _, _ in prepared])
    frame_vectors = embed_frames([frames for _, _, _, frames in prepared])

    points: list[models.PointStruct] = []

    for (candidate, _, color_vector, _), image_vector, frames in zip(prepared, image_vectors, frame_vectors):
        if image_vector is None:
            continue

        vector: dict[str, Any] = {"image": image_vector, "color": color_vector}
        if with_frames:
            vector["frames"] = frames or [image_vector]

        points.append(models.PointStruct(id=candidate["item_id"], vector=vector, payload=candidate["payload"]))

    return points


def ingest_page(
    client: QdrantClient,
    fetcher: SteamFetcher,
    executor: ThreadPoolExecutor,
    definitions: list[dict[str, Any]],
    indexed: dict[int, str | None],
    separately_sold: set[int] | None = None,
    with_frames: bool = False,
    added: dict[int, str | None] | None = None,
) -> int:
    """
    Downloads, embeds and uploads the new or updated items of a page in small batches.
    """
    candidates = get_download_candidates(fetcher, definitions, indexed, separately_sold, added)
    batch_size = max(1, settings.IMAGE_EMBEDDING_BATCH_SIZE)
    uploaded = 0

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        images = list(executor.map(
            download_image, [candidate["image_url"] for candidate in batch]))
        video_frames = list(executor.map(
            lambda candidate: (
                get_video_frames(candidate["video_url"], settings.FRAMES_PER_ITEM)
                if with_frames and candidate["video_url"] else []
            ),
            batch,
        ))

        try:
            points = build_points(batch, images, video_frames, with_frames)
        finally:
            for image in images:
                if image is not None:
                    image.close()

        if points:
            client.upload_points(
                collection_name=settings.COLLECTION_NAME,
                points=points,
                wait=True,
            )
            uploaded += len(points)
            write_heartbeat()

    return uploaded


def set_availability(client: QdrantClient, item_ids: list[int], available: bool) -> None:
    """
    Marks items as sold or no longer sold in the points shop, recording when they were first found missing.
    """
    removed_at = None if available else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    for start in range(0, len(item_ids), AVAILABILITY_BATCH_SIZE):
        batch = item_ids[start:start + AVAILABILITY_BATCH_SIZE]
        client.set_payload(
            collection_name=settings.COLLECTION_NAME,
            payload={"available": available},
            key="item",
            points=batch,
            wait=True,
        )
        client.set_payload(
            collection_name=settings.COLLECTION_NAME,
            payload={"removed_at": removed_at},
            key="timestamps",
            points=batch,
            wait=True,
        )


def set_sold_separately(client: QdrantClient, item_ids: list[int], sold_separately: bool) -> None:
    """
    Marks items as sold on their own, or as only coming in a bundle or not being sold to everyone.
    """
    for start in range(0, len(item_ids), AVAILABILITY_BATCH_SIZE):
        client.set_payload(
            collection_name=settings.COLLECTION_NAME,
            payload={"sold_separately": sold_separately},
            key="item",
            points=item_ids[start:start + AVAILABILITY_BATCH_SIZE],
            wait=True,
        )


def set_game_profile(client: QdrantClient, item_ids: list[int], game_profile: int | None) -> None:
    """
    Marks items as parts of a game profile, which are bought with it, or as not part of one when it's None.
    """
    for start in range(0, len(item_ids), AVAILABILITY_BATCH_SIZE):
        client.set_payload(
            collection_name=settings.COLLECTION_NAME,
            payload={"game_profile": game_profile},
            key="item",
            points=item_ids[start:start + AVAILABILITY_BATCH_SIZE],
            wait=True,
        )


def game_profile_parts(definitions: list[dict[str, Any]]) -> dict[int, int]:
    """
    The game profile each item comes with, from the game profiles in a page of the listing, which list their parts.
    """
    parts: dict[int, int] = {}
    for definition in definitions:
        if definition.get("community_item_class") == GAME_PROFILE_CLASS and definition.get("defid") is not None:
            for part in definition.get("bundle_defids") or []:
                parts.setdefault(int(part), int(definition["defid"]))
    return parts


def is_complete(item_ids: set[int], total_count: int | None) -> bool:
    """
    Checks that a listing has about as many items as the points shop said it would, so a listing that was cut short
    isn't mistaken for items going away.
    """
    return bool(total_count) and len(item_ids) >= total_count * MIN_LISTING_COVERAGE


def update_listing_state(
    client: QdrantClient,
    listed: set[int],
    total_count: int | None,
    separately_sold: set[int] | None,
    game_profiles: dict[int, int],
) -> None:
    """
    Marks stored items that the points shop no longer lists as unavailable and items that came back as available,
    which items are sold on their own and which game profile each part comes with. Items are never deleted, and
    nothing is marked from an incomplete listing.
    """
    if not is_complete(listed, total_count):
        logger.warning("Skipping availability update, the listing had %d of %s items", len(listed), total_count)
        return

    removed: list[int] = []
    returned: list[int] = []
    sold_separately: list[int] = []
    not_sold_separately: list[int] = []
    profile_changes: dict[int | None, list[int]] = {}

    for point in scroll_points(client, with_payload=["item.available", "item.sold_separately", "item.game_profile"]):
        item_id = int(point.id)
        item = (point.payload or {}).get("item", {})
        available = item.get("available", True) is not False

        if available and item_id not in listed:
            removed.append(item_id)
        elif not available and item_id in listed:
            returned.append(item_id)

        if separately_sold is not None:
            should_be = item_id in listed and item_id in separately_sold
            if item.get("sold_separately") is not should_be:
                (sold_separately if should_be else not_sold_separately).append(item_id)

        game_profile = game_profiles.get(item_id)
        if item.get("game_profile") != game_profile or "game_profile" not in item:
            profile_changes.setdefault(game_profile, []).append(item_id)

    set_availability(client, removed, available=False)
    set_availability(client, returned, available=True)
    set_sold_separately(client, sold_separately, sold_separately=True)
    set_sold_separately(client, not_sold_separately, sold_separately=False)
    for game_profile, item_ids in profile_changes.items():
        set_game_profile(client, item_ids, game_profile)

    logger.info(
        "Marked %d items as no longer sold, %d as sold again, %d as sold on their own, %d as not sold on their own "
        "and changed the game profile of %d",
        len(removed), len(returned), len(sold_separately), len(not_sold_separately),
        sum(len(item_ids) for item_ids in profile_changes.values()))


def current_sale_art(fetcher: SteamFetcher, events: dict[int, str]) -> dict[int, str]:
    """
    The titled artwork of the seasonal sale that's on, by the app Steam made for the sale. Steam names those apps by the
    year a sale starts, like "Winter Sale 2025", so a Winter Sale still on in January belongs to the year before. Empty
    outside the sales, and until the sale's app has listed items.
    """
    try:
        sale = fetcher.get_sale_art()
    except requests.RequestException as error:
        logger.warning("Could not read the store's front page: %s", error)
        return {}
    if sale is None:
        return {}

    season, image = sale
    today = datetime.now(UTC)
    year = today.year - 1 if season == "Winter" and today.month < 6 else today.year
    name = re.compile(rf"\b{season} Sale\b.*\b{year}\b")
    for app_id, app_name in events.items():
        if name.search(app_name):
            return {app_id: image}

    logger.info("The %s Sale %d is on, but its app has no listed items yet", season, year)
    return {}


def find_event_art(
    fetcher: SteamFetcher, apps: dict[Any, dict[str, Any]], stored: dict[int, dict[str, Any]],
) -> dict[int, str]:
    """
    New titled artwork for Steam's events, by app, saved so the site can keep showing it after an event ends. A
    seasonal sale's comes from the front page while the sale is on. Other events, like fests and the Steam Awards, get
    the picture of the page their store page leads to, looked up until one is found, since those pages can change or
    go away later. A picture found for more than one event, like that of a page a yearly fest reuses, is no one
    event's and is left out.
    """
    events: dict[int, str] = {}
    for app_id, info in apps.items():
        common = (info or {}).get("common") or {}
        if isinstance(app_id, int) and common.get("type") == SALE_APP_TYPE:
            events[app_id] = common.get("name") or ""
    art = current_sale_art(fetcher, events)

    for app_id in events:
        if app_id in art or stored.get(app_id, {}).get("share_image"):
            continue
        try:
            image = fetcher.get_event_page_art(app_id)
        except requests.RequestException as error:
            logger.warning("Could not read the store page of event %d: %s", app_id, error)
            continue
        if image:
            art[app_id] = image

    owners: dict[str, set[int]] = {}
    for app_id, payload in stored.items():
        if image := payload.get("share_image"):
            owners.setdefault(image, set()).add(app_id)
    for app_id, image in art.items():
        owners.setdefault(image, set()).add(app_id)
    for app_id, image in list(art.items()):
        if len(owners[image]) > 1:
            logger.info("Left out the artwork of %s, other events have it too: %s", events[app_id], image)
            del art[app_id]
        elif stored.get(app_id, {}).get("share_image") != image:
            logger.info("Found the artwork of %s: %s", events[app_id], image)
    return art


def stored_apps(client: QdrantClient) -> dict[int, dict[str, Any]]:
    """
    The stored details of every app in the apps collection, by app ID.
    """
    return {
        int(point.id): point.payload or {}
        for point in scroll_points(client, with_payload=True, collection_name=settings.APPS_COLLECTION_NAME)
    }


def update_apps(client: QdrantClient, fetcher: SteamFetcher) -> None:
    """
    Keeps the apps collection up to date: one point per app with listed items, holding its name, its type, like Game or
    Config for Steam's sale events, and the content descriptors Steam gives it, which the API uses to leave out adult
    content. Events also keep their titled artwork once it's found, and the day they started when it was set by hand
    for past events whose items don't tell it. The collection has no vectors, so writing to it is cheap, and only apps
    that changed are written. Apps that no longer have listed items stay, since their items do too. The apps are read
    again after looking for artwork, which takes minutes, so artwork or days set by hand in the meantime are kept.
    """
    if not client.collection_exists(collection_name=settings.APPS_COLLECTION_NAME):
        client.create_collection(collection_name=settings.APPS_COLLECTION_NAME, vectors_config={})

    art = find_event_art(fetcher, fetcher.apps, stored_apps(client))
    stored = stored_apps(client)

    wanted: dict[int, dict[str, Any]] = {}
    for app_id, info in fetcher.apps.items():
        if not isinstance(app_id, int):
            continue
        common = (info or {}).get("common") or {}
        wanted[app_id] = {
            "id": app_id,
            "name": common.get("name"),
            "type": common.get("type"),
            "content_descriptors": common.get("content_descriptors") or [],
        }
        if share_image := art.get(app_id) or stored.get(app_id, {}).get("share_image"):
            wanted[app_id]["share_image"] = share_image
        if started_on := stored.get(app_id, {}).get("started_on"):
            wanted[app_id]["started_on"] = started_on

    changed = [
        models.PointStruct(id=app_id, vector={}, payload=payload)
        for app_id, payload in wanted.items()
        if stored.get(app_id) != payload
    ]

    for start in range(0, len(changed), AVAILABILITY_BATCH_SIZE):
        client.upsert(
            collection_name=settings.APPS_COLLECTION_NAME,
            points=changed[start:start + AVAILABILITY_BATCH_SIZE],
            wait=True,
        )

    logger.info("Updated %d of %d apps", len(changed), len(wanted))


def run_cycle(client: QdrantClient, fetcher: SteamFetcher, executor: ThreadPoolExecutor) -> None:
    """
    Walks through every page of the points shop once, indexes new or updated items and updates which items are
    still sold.
    """
    ensure_collection(client)
    with_frames = has_frames_vector(client)
    if not with_frames:
        logger.warning("The collection has no frames vector, recreate it to search all frames of animated items")
    indexed, added = get_indexed_items(client)
    logger.info("Found %d indexed items in the database", len(indexed))

    fetcher.reset()
    separately_sold, separately_sold_total = fetcher.get_separately_sold_ids()
    if not is_complete(separately_sold, separately_sold_total):
        logger.warning("Items sold on their own are unknown this cycle, the listing had %d of %s items",
                       len(separately_sold), separately_sold_total)
        separately_sold = None

    uploaded = 0
    listed: set[int] = set()
    game_profiles: dict[int, int] = {}

    while definitions := fetcher.next_page():
        listed.update(int(definition["defid"])
                      for definition in definitions if definition.get("defid") is not None)
        game_profiles.update(game_profile_parts(definitions))
        uploaded += ingest_page(client, fetcher, executor,
                                definitions, indexed, separately_sold, with_frames, added)
        write_heartbeat()

    logger.info("Ingestion cycle finished, indexed %d new or updated items",
                uploaded)

    update_listing_state(client, listed, fetcher.total_count, separately_sold, game_profiles)

    try:
        update_apps(client, fetcher)
    except Exception:
        logger.exception("Could not update the apps collection")


def main() -> None:
    if not is_model_ready():
        raise SystemExit(f"Could not load embedding model {settings.MODEL_NAME}")

    write_heartbeat()
    client = QdrantClient(url=settings.DATABASE_URL, timeout=60)
    fetcher = SteamFetcher()

    with ThreadPoolExecutor(max_workers=max(1, settings.IMAGE_DOWNLOAD_WORKERS)) as executor:
        while True:
            try:
                run_cycle(client, fetcher, executor)
                delay = settings.INGESTION_INTERVAL_SECONDS
            except Exception:
                logger.exception("Ingestion cycle failed")
                delay = settings.INGESTION_RETRY_SECONDS

            sleep_with_heartbeat(delay)


if __name__ == "__main__":
    main()
