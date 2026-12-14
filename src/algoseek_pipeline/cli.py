"""Entry point for batch jobs: `uv run algoseek-pipeline <command>`."""

import argparse
import logging
from pathlib import Path

from algoseek_pipeline import ingest, transform
from algoseek_pipeline.config import get_settings
from algoseek_pipeline.storage import LocalStore, S3Store, Store


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="algoseek-pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Ingest new/changed vendor files from the raw bucket to bronze")

    local = sub.add_parser("ingest-local", help="Ingest local vendor CSV(s) to a bronze dir")
    local.add_argument("files", nargs="+", type=Path)
    local.add_argument("--out", type=Path, default=Path("data/bronze"))

    sub.add_parser("silver", help="Rebuild silver in the curated bucket from bronze")

    silver_local = sub.add_parser("silver-local", help="Rebuild a local silver dir from bronze")
    silver_local.add_argument("--bronze", type=Path, default=Path("data/bronze"))
    silver_local.add_argument("--out", type=Path, default=Path("data/silver"))

    args = parser.parse_args()

    if args.command == "ingest":
        results = ingest.ingest_new_files()
        skipped = sum(r.skipped for r in results)
        print(f"{len(results) - skipped} ingested, {skipped} unchanged")
    elif args.command == "ingest-local":
        for f in args.files:
            r = ingest.ingest_local(f, args.out)
            status = "unchanged, skipped" if r.skipped else f"run={r.run}, {r.rows} rows"
            print(f"{r.source}: {status}")
            for key in r.files:
                print(f"  {args.out / key}")
    elif args.command == "silver":
        s = get_settings()
        bronze = S3Store(s.curated_bucket, s.bronze_prefix)
        silver = S3Store(s.curated_bucket, s.silver_prefix, client=bronze.client)
        _report(transform.run_silver(bronze, silver), silver)
    elif args.command == "silver-local":
        out = LocalStore(args.out)
        _report(transform.run_silver(LocalStore(args.bronze), out), out)


def _report(keys: list[str], silver: Store) -> None:
    print(f"wrote {len(keys)} silver partition(s)")
    for key in keys:
        print(f"  {silver.uri(key)}")
