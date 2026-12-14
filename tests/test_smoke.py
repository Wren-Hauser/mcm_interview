from fastapi.testclient import TestClient

from algoseek_pipeline import s3 as s3_utils
from algoseek_pipeline.config import Settings


def test_health(api_client: TestClient) -> None:
    assert api_client.get("/health").json() == {"status": "ok"}


def test_s3_roundtrip(s3, settings: Settings) -> None:
    s3_utils.put_bytes(settings.raw_bucket, "us-equity/2024/20240102.csv", b"hello", client=s3)
    assert list(s3_utils.list_keys(settings.raw_bucket, "us-equity/", client=s3)) == [
        "us-equity/2024/20240102.csv"
    ]
    assert (
        s3_utils.get_bytes(settings.raw_bucket, "us-equity/2024/20240102.csv", client=s3)
        == b"hello"
    )
