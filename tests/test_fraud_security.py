from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_engine.api import app
from fraud_engine.features import FEATURE_COLUMNS, extract_causal_features
from fraud_engine.model import (
    ModelIntegrityError,
    build_fraud_classifier,
    load_verified_model,
    save_verified_model,
)
from fraud_engine.security import pseudonymize_pii
from scripts.train_fraud import generate_imbalanced_transactions


def test_strict_causal_features_have_zero_future_leakage():
    """Altera uma transação futura e comprova que as features passadas permanecem idênticas."""
    t0 = datetime(2026, 11, 1, 10, 0, 0, tzinfo=UTC)
    base_records = [
        {"tx_id": "1", "account_id": "acc_1", "timestamp": t0, "amount": 100.0, "device_id": "d1", "country": "BR"},
        {"tx_id": "2", "account_id": "acc_1", "timestamp": t0 + timedelta(minutes=10), "amount": 120.0, "device_id": "d1", "country": "BR"},
        {"tx_id": "3", "account_id": "acc_1", "timestamp": t0 + timedelta(minutes=20), "amount": 5000.0, "device_id": "d_evil", "country": "RU"},
    ]
    modified_records = [
        base_records[0],
        base_records[1],
        {"tx_id": "3", "account_id": "acc_1", "timestamp": t0 + timedelta(minutes=20), "amount": 99999.0, "device_id": "d_other", "country": "CN"},
    ]

    feat_a = extract_causal_features(pd.DataFrame(base_records)).iloc[:2]
    feat_b = extract_causal_features(pd.DataFrame(modified_records)).iloc[:2]

    pd.testing.assert_frame_equal(feat_a, feat_b)


def test_pii_pseudonymization_hides_raw_account():
    raw_account = "acc_987654321"
    pseudo = pseudonymize_pii(raw_account, "super-secret-hmac-key-32-bytes!!")
    assert raw_account not in pseudo
    assert len(pseudo) == 16


def test_model_tampering_detection(tmp_path: Path):
    df = generate_imbalanced_transactions(n_accounts=40, n_transactions=500, seed=11)
    X = extract_causal_features(df)[FEATURE_COLUMNS]
    y = df["is_fraud"].to_numpy(dtype=int)

    model_file = tmp_path / "fraud.joblib"
    clf = build_fraud_classifier(random_state=11)
    clf.fit(X, y)
    save_verified_model(clf, model_file)

    with model_file.open("ab") as f:
        f.write(b"\x01")

    with pytest.raises(ModelIntegrityError):
        load_verified_model(model_file)


def test_api_scores_legitimate_vs_account_takeover(tmp_path: Path):
    df = generate_imbalanced_transactions(n_accounts=80, n_transactions=1500, seed=42)
    X = extract_causal_features(df)[FEATURE_COLUMNS]
    y = df["is_fraud"].to_numpy(dtype=int)

    model_file = tmp_path / "api_fraud.joblib"
    clf = build_fraud_classifier(random_state=42)
    clf.fit(X, y)
    save_verified_model(clf, model_file)
    app.state.model = load_verified_model(model_file)

    client = TestClient(app)

    history = [
        {
            "tx_id": "hist_01",
            "account_id": "acc_vip_01",
            "timestamp": "2026-11-20T14:00:00Z",
            "amount": 150.0,
            "device_id": "dev_iphone_15",
            "country": "BR",
        },
        {
            "tx_id": "hist_02",
            "account_id": "acc_vip_01",
            "timestamp": "2026-11-21T15:30:00Z",
            "amount": 165.0,
            "device_id": "dev_iphone_15",
            "country": "BR",
        },
    ]

    # 1. Transação coerente com o perfil -> APPROVE
    legit_resp = client.post(
        "/v1/risk/score",
        json={
            "transaction": {
                "tx_id": "tx_legit_99",
                "account_id": "acc_vip_01",
                "timestamp": "2026-11-22T14:15:00Z",
                "amount": 158.0,
                "device_id": "dev_iphone_15",
                "country": "BR",
            },
            "recent_history": history,
        },
    )
    assert legit_resp.status_code == 200
    assert legit_resp.json()["action"] == "APPROVE"
    assert legit_resp.json()["account_pseudonym"] != "acc_vip_01"

    # 2. Account Takeover (dispositivo novo, país estrangeiro, valor 12x maior, madrugada) -> BLOCK
    fraud_resp = client.post(
        "/v1/risk/score",
        json={
            "transaction": {
                "tx_id": "tx_ato_100",
                "account_id": "acc_vip_01",
                "timestamp": "2026-11-22T03:12:00Z",
                "amount": 2100.0,
                "device_id": "dev_linux_tor_99",
                "country": "RU",
            },
            "recent_history": history,
        },
    )
    assert fraud_resp.status_code == 200
    body = fraud_resp.json()
    assert body["action"] == "BLOCK"
    assert "NEW_UNRECOGNIZED_DEVICE" in body["risk_drivers"]
    assert "NEW_GEOLOCATION_COUNTRY" in body["risk_drivers"]