from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATABASE_URL: str = "http://qdrant:6333"
    COLLECTION_NAME: str = "Steam-Style-Items"
    APPS_COLLECTION_NAME: str = "Steam-Style-Apps"
    MODEL_NAME: str = "google/siglip2-base-patch16-224"
    IMAGE_EMBEDDING_DIM: int = 768
    IMAGE_EMBEDDING_BATCH_SIZE: int = 16
    IMAGE_DOWNLOAD_WORKERS: int = 12
    FRAMES_PER_ITEM: int = 8
    DEVICE: str = "cpu"

    INGESTION_INTERVAL_SECONDS: int = 3600
    INGESTION_RETRY_SECONDS: int = 300
    PROFILE_PREVIEW_URL: str = "https://steamcommunity.com/id/MayorCarol/"

    COLOR_HUE_BINS: int = 24
    COLOR_SAT_BINS: int = 3
    COLOR_VAL_BINS: int = 3
    COLOR_SIGMA_H: float = 0.05
    COLOR_SIGMA_S: float = 0.25
    COLOR_SIGMA_V: float = 0.25
    COLOR_POWER: float = 0.5


settings = Settings()
