import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    PIPELINE_DIR: str = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "pipeline")
    )
    UPLOAD_DIR: str = "/tmp/dar_jobs"
    MAX_UPLOAD_MB: int = 500
    CORS_ORIGINS: list[str] = ["*"]
    MODEL_PATH: str = "best.pt"
    SAM_PATH: str = "sam2.1_t.pt"
    JOB_TTL_SECONDS: int = 600

    class Config:
        env_file = ".env"


settings = Settings()
