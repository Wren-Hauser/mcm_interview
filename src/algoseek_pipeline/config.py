"""Runtime configuration, read from env vars (prefix ALGOSEEK_) or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALGOSEEK_", env_file=".env", extra="ignore")

    aws_region: str = "us-east-1"
    # Set to e.g. http://localhost:9000 for MinIO/LocalStack; None means real AWS.
    s3_endpoint_url: str | None = None

    # Landing zone where AlgoSeek delivers vendor files (treated as immutable).
    raw_bucket: str = "algoseek-raw"
    raw_prefix: str = "us-equity/"

    # Our own bucket for cleaned / derived datasets.
    curated_bucket: str = "algoseek-curated"
    bronze_prefix: str = "bronze/us-equity/"
    silver_prefix: str = "silver/us-equity/"

    # If set, the API reads silver from this local directory instead of S3 (local dev).
    silver_local_dir: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
