# AlgoSeek US Equities pipeline

Brings the AlgoSeek US Equities files that land in S3 into internal use, and ends with a way to answer
*"give me the historical daily volatility time series for META"*.

## Stack
uv · polars · boto3 · FastAPI · pytest + moto (in-memory S3 for tests)

## Quickstart
```bash
uv sync                       # create .venv and install deps
uv run pytest                 # tests (S3 is mocked by moto, so no AWS needed)
uv run ruff check . && uv run ruff format .
uv run uvicorn algoseek_pipeline.api:app --reload   # http://127.0.0.1:8000/docs
uv run algoseek-pipeline ingest                      # raw bucket -> s3://<curated>/bronze/...
uv run algoseek-pipeline ingest-local src/algoseek_pipeline/sample_data.csv   # -> data/bronze/
uv run algoseek-pipeline silver                      # bronze -> s3://<curated>/silver/...
uv run algoseek-pipeline silver-local                # data/bronze -> data/silver/
```

Configuration is read from `ALGOSEEK_*` env vars or `.env` (see `.env.example`).

## Layout
```
src/algoseek_pipeline/
  config.py     settings (buckets, region, optional S3 endpoint for MinIO/LocalStack)
  s3.py         boto3 helpers (list/get/put): all S3 access goes through here
  storage.py    Store interface with LocalStore / S3Store backends
  ingest.py     bronze: vendor rows stored verbatim, date=/secid=/run=/<file>.csv
  transform.py  silver: latest bronze run -> typed, cleaned, validated
                -> date=/secid=/minute_bars.csv; daily_volatility(start, end, lookback, strategy)
  api.py        FastAPI: /health, /securities/{ticker}/volatility
  cli.py        batch entry point
tests/          pytest; `s3` fixture gives a moto-backed bucket pair
```

## Asking for META's volatility
```bash
# against local silver (from `silver-local`) instead of S3:
ALGOSEEK_SILVER_LOCAL_DIR=data/silver uv run uvicorn algoseek_pipeline.api:app
curl "localhost:8000/securities/META/volatility?start=2026-01-01&end=2026-06-30&lookback=21&strategy=yang_zhang"
```
Query params: `start`, `end` (default: all history), `lookback` (trading days, default 21),
`strategy` (`close_to_close` | `parkinson` | `garman_klass` | `rogers_satchell` | `yang_zhang` |
`realized`), `annualize` (default true). The ticker is resolved to a SecId as of `end`, so META
includes its FB-era history.
