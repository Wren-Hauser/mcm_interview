from collections.abc import Iterator

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from algoseek_pipeline.api import app
from algoseek_pipeline.config import Settings


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    # Fake creds so nothing can ever hit real AWS from tests.
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(var, "testing")
    return Settings(s3_endpoint_url=None)


@pytest.fixture
def s3(settings: Settings) -> Iterator[object]:
    """In-memory S3 (moto) with the raw and curated buckets created."""
    with mock_aws():
        client = boto3.client("s3", region_name=settings.aws_region)
        client.create_bucket(Bucket=settings.raw_bucket)
        client.create_bucket(Bucket=settings.curated_bucket)
        yield client


@pytest.fixture
def api_client() -> TestClient:
    return TestClient(app)
