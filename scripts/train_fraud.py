import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_engine.features import FEATURE_COLUMNS, extract_causal_features
from fraud_engine.model import (
    build_fraud_classifier,
    evaluate_fraud_metrics,
    find_cost_optimal_threshold,
    save_verified_model,
)


def generate_imbalanced_transactions(
    n_accounts: int = 250,
    n_transactions: int = 6000,
    fraud_rate: float = 0.0085,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera histórico transacional realista com desbalanceamento extremo (<1% fraude)."""
    rng = np.random.default_rng(seed)
    accounts = [f"acc_{i:04d}" for i in range(n_accounts)]
    account_base_amt = {acc: float(rng.uniform(40.0, 350.0)) for acc in accounts}
    account_home_dev = {acc: f"dev_{acc}_primary" for acc in accounts}

    start_dt = datetime(2026, 10, 1, 8, 0, 0, tzinfo=UTC)
    rows: list[dict[str, object]] = []

    for idx in range(n_transactions):
        acc = str(rng.choice(accounts))
        curr_dt = start_dt + timedelta(minutes=idx * 4, seconds=int(rng.integers(0, 55)))
        is_fraud = int(rng.random() < fraud_rate)

        if is_fraud == 1:
            # Padrão ATO: dispositivo desconhecido, país estrangeiro, valor alto e horário atípico
            amount = round(account_base_amt[acc] * float(rng.uniform(4.5, 11.0)), 2)
            device_id = f"dev_unknown_{rng.integers(1000, 9999)}"
            country = str(rng.choice(["RU", "NG", "CN", "RO"]))
            curr_dt = curr_dt.replace(hour=int(rng.integers(1, 5)))
        else:
            amount = round(max(5.0, float(rng.normal(account_base_amt[acc], account_base_amt[acc] * 0.25))), 2)
            device_id = account_home_dev[acc]
            country = "BR"

        rows.append(
            {
                "tx_id": f"tx_{idx:06d}",
                "account_id": acc,
                "timestamp": curr_dt,
                "amount": amount,
                "device_id": device_id,
                "country": country,
                "is_fraud": is_fraud,
            }
        )

    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    df = generate_imbalanced_transactions(seed=42)

    # Extração causal sobre a linha do tempo ordenada
    X_all = extract_causal_features(df)[FEATURE_COLUMNS]
    y_all = df["is_fraud"].to_numpy(dtype=int)

    # Split cronológico Out-of-Time (80% passado -> treino, 20% futuro -> teste)
    split_idx = int(len(df) * 0.80)
    X_train, X_oot = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
    y_train, y_oot = y_all[:split_idx], y_all[split_idx:]

    clf = build_fraud_classifier(random_state=42)
    clf.fit(X_train, y_train)

    oot_probs = clf.predict_proba(X_oot)[:, 1]
    optimal_threshold = find_cost_optimal_threshold(y_oot, oot_probs, fn_cost=100.0, fp_cost=5.0)
    metrics = evaluate_fraud_metrics(y_oot, oot_probs, threshold=optimal_threshold)

    model_path = Path("artifacts/fraud_hgb_v1.joblib")
    digest = save_verified_model(clf, model_path)

    report = {
        "total_transactions": len(df),
        "fraud_prevalence_pct": round(float(y_all.mean() * 100), 3),
        "oot_metrics": metrics,
        "sha256": digest,
        "model_path": str(model_path),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()