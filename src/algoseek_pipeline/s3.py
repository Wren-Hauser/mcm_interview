"""Thin boto3 helpers. Keep all S3 access here so it is easy to mock and swap."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import boto3
from botocore.exceptions import ClientError

from algoseek_pipeline.config import Settings, get_settings

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


def s3_client(settings: Settings | None = None) -> "S3Client":
    s = settings or get_settings()
    return boto3.client("s3", region_name=s.aws_region, endpoint_url=s.s3_endpoint_url or None)


def list_keys(bucket: str, prefix: str = "", client: "S3Client | None" = None) -> Iterator[str]:
    client = client or s3_client()
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"]


def get_bytes(bucket: str, key: str, client: "S3Client | None" = None) -> bytes:
    client = client or s3_client()
    return client.get_object(Bucket=bucket, Key=key)["Body"].read()


def put_bytes(bucket: str, key: str, data: bytes, client: "S3Client | None" = None) -> None:
    client = client or s3_client()
    client.put_object(Bucket=bucket, Key=key, Body=data)


def exists(bucket: str, key: str, client: "S3Client | None" = None) -> bool:
    client = client or s3_client()
    try:
        client.head_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return False
        raise
    return True
