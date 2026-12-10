import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from fraud_engine.config import settings
from fraud_engine.decision import RiskAction, determine_risk_action
from fraud_engine.features import FEATURE_COLUMNS, extract_causal_features
from fraud_engine.model import extract_risk_drivers, load_verified_model
from fraud_engine.security import deduplicate_transactions, pseudonymize_pii, sanitize_token

logger = logging.getLogger("fraud_engine.audit")
logging.basicConfig(level=logging.INFO, format="%(message)s")


class TransactionEvent(BaseModel):
    tx_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    account_id: str = Field(..., min_length=1, max_length=64)
    timestamp: datetime
    amount: float = Field(..., gt=0.0, le=1_000_000.0)
    device_id: str = Field(..., min_length=1, max_length=64)
    country: str = Field(..., min_length=2, max_length=3, pattern=r"^[A-Z]{2,3}$")


class ScoreRequest(BaseModel):
    transaction: TransactionEvent
    recent_history: list[TransactionEvent] = Field(
        default_factory=list,
        max_length=settings.max_history_events,
    )


class ScoreResponse(BaseModel):
    tx_id: str
    account_pseudonym: str
    action: RiskAction
    fraud_probability: float
    risk_drivers: list[str]
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_verified_model(settings.model_path)
    yield


app = FastAPI(
    title="Fraud Behavioral Risk Engine",
    version="1.0.0",
    docs_url="/docs" if settings.env != "production" else None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/risk/score", response_model=ScoreResponse)
def score_transaction(payload: ScoreRequest) -> ScoreResponse:
    start = time.perf_counter()

    if not hasattr(app.state, "model") or app.state.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo antifraude indisponível.",
        )

    target_dict = payload.transaction.model_dump()
    history_dicts = [
        ev.model_dump()
        for ev in payload.recent_history
        if ev.account_id == payload.transaction.account_id
        and ev.timestamp < payload.transaction.timestamp
    ]

    combined = deduplicate_transactions([*history_dicts, target_dict])
    df = pd.DataFrame(combined)

    features_df = extract_causal_features(df)
    target_features = features_df.iloc[[-1]][FEATURE_COLUMNS]

    fraud_prob = float(app.state.model.predict_proba(target_features)[0, 1])
    drivers = extract_risk_drivers(target_features.iloc[0])
    action = determine_risk_action(
        fraud_probability=fraud_prob,
        drivers=drivers,
        block_threshold=settings.block_threshold,
        stepup_threshold=settings.stepup_threshold,
    )

    tx_id_clean = sanitize_token(payload.transaction.tx_id)
    account_pseudo = pseudonymize_pii(payload.transaction.account_id, settings.log_hmac_key)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    logger.info(
        json.dumps(
            {
                "event": "fraud_risk_evaluation",
                "tx_id": tx_id_clean,
                "account_pseudonym": account_pseudo,
                "action": action.value,
                "fraud_probability": round(fraud_prob, 4),
                "risk_drivers": drivers,
                "latency_ms": latency_ms,
            }
        )
    )

    return ScoreResponse(
        tx_id=tx_id_clean,
        account_pseudonym=account_pseudo,
        action=action,
        fraud_probability=round(fraud_prob, 4),
        risk_drivers=drivers,
        latency_ms=latency_ms,
    )