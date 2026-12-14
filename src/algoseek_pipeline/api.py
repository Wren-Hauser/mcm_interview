"""Stage 3: user-facing API.  Run with: uv run uvicorn algoseek_pipeline.api:app --reload

Reads silver (S3, or a local dir if ALGOSEEK_SILVER_LOCAL_DIR is set) and computes volatility
on request.
"""

import math
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel

from algoseek_pipeline import transform
from algoseek_pipeline.config import get_settings
from algoseek_pipeline.storage import LocalStore, S3Store, Store
from algoseek_pipeline.transform import VolatilityStrategy

app = FastAPI(title="AlgoSeek US Equities")


def get_silver_store() -> Store:
    s = get_settings()
    if s.silver_local_dir:
        return LocalStore(Path(s.silver_local_dir))
    return S3Store(s.curated_bucket, s.silver_prefix)


class VolatilityPoint(BaseModel):
    date: date
    sec_id: int
    ticker: str  # as traded on that date (e.g. FB before the rename to META)
    volatility: float | None  # null until a full lookback window of history exists


class VolatilityResponse(BaseModel):
    ticker: str
    strategy: VolatilityStrategy
    lookback: int
    annualized: bool
    points: list[VolatilityPoint]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/securities/{ticker}/volatility", response_model=VolatilityResponse)
def get_volatility(
    ticker: str,
    silver: Annotated[Store, Depends(get_silver_store)],
    start: Annotated[date | None, Query(description="First date (default: all history)")] = None,
    end: Annotated[date | None, Query(description="Last date (default: latest data)")] = None,
    lookback: Annotated[int, Query(ge=2, le=2520, description="Trading days per window")] = 21,
    strategy: VolatilityStrategy = VolatilityStrategy.CLOSE_TO_CLOSE,
    annualize: bool = True,
) -> VolatilityResponse:
    """Daily volatility time series for the security currently trading as `ticker`."""
    start = start or date.min
    end = end or date.max
    if start > end:
        raise HTTPException(status_code=422, detail=f"start {start} is after end {end}")

    data = transform.read_silver(silver, end=end)
    if data.is_empty():
        raise HTTPException(status_code=404, detail=f"no data for ticker {ticker.upper()}")

    vol = transform.daily_volatility(
        data, start, end, lookback, strategy, tickers=[ticker], annualize=annualize
    )
    if vol.is_empty():
        raise HTTPException(status_code=404, detail=f"no data for ticker {ticker.upper()}")

    points = [
        VolatilityPoint(
            date=r["Date"],
            sec_id=r["SecId"],
            ticker=r["Ticker"],
            volatility=None
            if r["volatility"] is None or math.isnan(r["volatility"])
            else r["volatility"],
        )
        for r in vol.iter_rows(named=True)
    ]
    return VolatilityResponse(
        ticker=ticker.upper(),
        strategy=strategy,
        lookback=lookback,
        annualized=annualize,
        points=points,
    )
