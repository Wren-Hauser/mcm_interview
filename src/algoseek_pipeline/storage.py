"""Key/value file storage with local-disk and S3 backends, so pipeline code is backend-agnostic.

Keys are always POSIX-style relative paths (e.g. "date=20260102/secid=1/run=1/x.csv").
"""

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from algoseek_pipeline import s3

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client


class Store(Protocol):
    def read(self, key: str) -> bytes: ...
    def write(self, key: str, data: bytes) -> None: ...
    def list(self, prefix: str = "") -> Iterator[str]: ...
    def delete(self, key: str) -> None: ...
    def uri(self, key: str) -> str: ...


class LocalStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def read(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def write(self, key: str, data: bytes) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)  # atomic: readers never see a half-written file

    def list(self, prefix: str = "") -> Iterator[str]:
        if not self.root.exists():
            return
        for p in sorted(self.root.rglob("*")):
            key = p.relative_to(self.root).as_posix()
            if p.is_file() and key.startswith(prefix) and not key.endswith(".tmp"):
                yield key

    def delete(self, key: str) -> None:
        (self.root / key).unlink(missing_ok=True)

    def uri(self, key: str) -> str:
        return (self.root / key).as_posix()


class S3Store:
    def __init__(self, bucket: str, prefix: str = "", client: "S3Client | None" = None) -> None:
        self.bucket = bucket
        self.prefix = prefix
        self.client = client or s3.s3_client()

    def read(self, key: str) -> bytes:
        return s3.get_bytes(self.bucket, self.prefix + key, client=self.client)

    def write(self, key: str, data: bytes) -> None:
        s3.put_bytes(self.bucket, self.prefix + key, data, client=self.client)

    def list(self, prefix: str = "") -> Iterator[str]:
        for key in s3.list_keys(self.bucket, self.prefix + prefix, client=self.client):
            yield key.removeprefix(self.prefix)

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self.prefix + key)

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{self.prefix}{key}"
