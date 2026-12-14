"""Stage 1 (bronze): AlgoSeek vendor files -> bronze, stored exactly as delivered.

No cleaning, typing or validation happens here (that is silver, see transform.py). Every
value is kept as the vendor's original string, with the vendor's original column names.
Rows are only split into partitions:

    date=<Date>/secid=<SecId>/run=<n>/<source file>.csv

`run` is per source file: the first delivery of a file is run=1, and each re-upload of that
file with different content gets the next run. Older runs are never touched, so bronze keeps
the full history of what the vendor sent. Re-ingesting identical bytes is a no-op.

Each ingest writes its partitions first and a manifest last:

    _manifests/<source file>/run=<n>.json

The manifest is the commit marker: readers only trust runs that have one.
"""

import gzip
import hashlib
import io
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from algoseek_pipeline.config import Settings, get_settings
from algoseek_pipeline.storage import LocalStore, S3Store, Store

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client

log = logging.getLogger(__name__)

PARTITION_COLUMNS = ("Date", "SecId")
MANIFEST_PREFIX = "_manifests/"
# Partition values come from vendor data; anything not path-safe goes to a holding partition.
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9._-]+$")
INVALID_PARTITION = "__invalid__"
_RUN_FILE = re.compile(r"run=(\d+)\.json$")


class BronzeError(ValueError):
    """The file cannot be stored in bronze at all (unreadable, or no partition columns)."""


@dataclass(frozen=True)
class IngestResult:
    source: str
    run: int | None  # None when skipped
    rows: int = 0
    files: tuple[str, ...] = ()

    @property
    def skipped(self) -> bool:
        return self.run is None


def source_id_for(raw_key: str, raw_prefix: str = "") -> str:
    """Stable, flat name for a vendor file: us-equity/2026/20260102.csv.gz -> 2026__20260102.csv"""
    return raw_key.removeprefix(raw_prefix).removesuffix(".gz").replace("/", "__")


def read_raw(data: bytes) -> pl.DataFrame:
    """Read a vendor CSV (optionally gzipped) with every column as an unmodified string."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    try:
        df = pl.read_csv(io.BytesIO(data), infer_schema=False, empty_string_is_null=False)
    except pl.exceptions.PolarsError as e:
        raise BronzeError(f"unreadable CSV: {e}") from e
    missing = [c for c in PARTITION_COLUMNS if c not in df.columns]
    if missing:
        raise BronzeError(f"cannot partition, missing columns: {missing}")
    return df


def _partition_value(v: str | None) -> str:
    return v if v and _SAFE_VALUE.match(v) else INVALID_PARTITION


def partition(df: pl.DataFrame) -> dict[tuple[str, str], pl.DataFrame]:
    """Split rows by (Date, SecId), keeping original row order within each partition."""
    keyed = df.with_columns(
        pl.col(c).map_elements(_partition_value, return_dtype=pl.String).alias(f"__{c}")
        for c in PARTITION_COLUMNS
    )
    parts = keyed.partition_by([f"__{c}" for c in PARTITION_COLUMNS], as_dict=True)
    return {
        (str(k[0]), str(k[1])): part.drop(f"__{c}" for c in PARTITION_COLUMNS)
        for k, part in parts.items()
    }


def manifests(bronze: Store, source_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """All committed manifests, grouped by source id, sorted by run."""
    prefix = MANIFEST_PREFIX + (f"{source_id}/" if source_id else "")
    out: dict[str, list[dict[str, Any]]] = {}
    for key in bronze.list(prefix):
        if _RUN_FILE.search(key):
            m = json.loads(bronze.read(key))
            out.setdefault(m["source_id"], []).append(m)
    for runs in out.values():
        runs.sort(key=lambda m: m["run"])
    return out


def ingest_bytes(data: bytes, source_id: str, source_uri: str, bronze: Store) -> IngestResult:
    """Write one vendor file into bronze as a new run, unless identical to the latest run."""
    sha256 = hashlib.sha256(data).hexdigest()
    runs = manifests(bronze, source_id).get(source_id, [])
    if runs and runs[-1]["sha256"] == sha256:
        return IngestResult(source_uri, run=None)
    run = runs[-1]["run"] + 1 if runs else 1

    df = read_raw(data)
    files = []
    for (date, secid), part in sorted(partition(df).items()):
        key = f"date={date}/secid={secid}/run={run}/{source_id}"
        bronze.write(key, part.write_csv().encode())
        files.append(key)

    manifest = {
        "source_id": source_id,
        "source": source_uri,
        "sha256": sha256,
        "run": run,
        "rows": df.height,
        "columns": df.columns,
        "files": files,
        "ingested_at": datetime.now(UTC).isoformat(),
    }
    bronze.write(f"{MANIFEST_PREFIX}{source_id}/run={run}.json", json.dumps(manifest).encode())
    return IngestResult(source_uri, run=run, rows=df.height, files=tuple(files))


def ingest_local(src: Path, out_dir: Path) -> IngestResult:
    """Ingest one local vendor file into a local bronze directory."""
    return ingest_bytes(src.read_bytes(), source_id_for(src.name), str(src), LocalStore(out_dir))


def ingest_new_files(
    *, settings: Settings | None = None, client: "S3Client | None" = None
) -> list[IngestResult]:
    """Ingest every vendor CSV in the raw bucket that is new or has changed since last run.

    A file that cannot be stored at all is logged and skipped; the rest still load.
    """
    s = settings or get_settings()
    raw = S3Store(s.raw_bucket, s.raw_prefix, client=client)
    bronze = S3Store(s.curated_bucket, s.bronze_prefix, client=raw.client)
    results: list[IngestResult] = []
    for key in raw.list():
        if not key.endswith((".csv", ".csv.gz")):
            continue
        try:
            result = ingest_bytes(raw.read(key), source_id_for(key), raw.uri(key), bronze)
        except BronzeError as e:
            log.error("rejected %s: %s", raw.uri(key), e)
            continue
        if result.skipped:
            log.info("unchanged %s", key)
        else:
            log.info("ingested %s as run=%d (%d rows)", key, result.run, result.rows)
        results.append(result)
    return results
