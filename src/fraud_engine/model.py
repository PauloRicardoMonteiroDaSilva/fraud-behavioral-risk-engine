import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

from fraud_engine.features import FEATURE_COLUMNS


class ModelIntegrityError(RuntimeError):
    """Lançada quando o hash SHA-256 do artefato não corresponde ao manifesto."""


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_fraud_classifier(random_state: int = 42) -> HistGradientBoostingClassifier:
    """Constrói GBDT regularizado e ponderado para desbalanceamento extremo (<1%)."""
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=random_state,
    )


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    fn_cost: float = 100.0,
    fp_cost: float = 5.0,
) -> float:
    """Encontra o limiar de probabilidade que minimiza o prejuízo financeiro esperado."""
    best_threshold = 0.5
    lowest_cost = float("inf")

    for threshold in np.linspace(0.05, 0.95, 91):
        preds = (y_probs >= threshold).astype(int)
        _tn, fp, fn, _tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        total_cost = (fn * fn_cost) + (fp * fp_cost)
        if total_cost < lowest_cost:
            lowest_cost = total_cost
            best_threshold = float(threshold)

    return round(best_threshold, 4)


def evaluate_fraud_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Avalia PR-AUC, ROC-AUC, Recall a 1% de FPR e métricas no limiar calibrado."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    recall_at_1pct_fpr = float(tpr[np.searchsorted(fpr, 0.01, side="right") - 1])

    preds = (y_probs >= threshold).astype(int)
    _tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))

    return {
        "pr_auc": round(float(average_precision_score(y_true, y_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_probs)), 4),
        "recall_at_1pct_fpr": round(recall_at_1pct_fpr, 4),
        "calibrated_threshold": threshold,
        "precision_at_threshold": round(precision, 4),
        "recall_at_threshold": round(recall, 4),
    }

def extract_risk_drivers(feature_row: pd.Series) -> list[str]:
    """Extrai códigos explicáveis de desvio comportamental da transação avaliada."""
    drivers: list[str] = []
    if float(feature_row["is_new_device"]) == 1.0:
        drivers.append("NEW_UNRECOGNIZED_DEVICE")
    if float(feature_row["is_new_country"]) == 1.0:
        drivers.append("NEW_GEOLOCATION_COUNTRY")
    if float(feature_row["amount_to_user_mean_ratio"]) >= 3.0:
        drivers.append(f"HIGH_AMOUNT_RATIO ({feature_row['amount_to_user_mean_ratio']:.1f}x)")
    if float(feature_row["tx_count_1h"]) >= 3.0:
        drivers.append(f"VELOCITY_BURST_1H ({int(feature_row['tx_count_1h'])}_tx)")
    if float(feature_row["is_off_hours"]) == 1.0:
        drivers.append("OFF_HOURS_ACTIVITY")
    return drivers or ["BASELINE_BEHAVIOR"]


def save_verified_model(model: HistGradientBoostingClassifier, model_path: Path) -> str:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS}, model_path)
    digest = compute_sha256(model_path)
    checksum_path = model_path.with_suffix(model_path.suffix + ".sha256")
    checksum_path.write_text(digest, encoding="utf-8")
    return digest


def load_verified_model(model_path: Path) -> HistGradientBoostingClassifier:
    checksum_path = model_path.with_suffix(model_path.suffix + ".sha256")
    if not model_path.exists() or not checksum_path.exists():
        raise FileNotFoundError(f"Artefato ou checksum ausente em: {model_path}")

    expected = checksum_path.read_text(encoding="utf-8").strip()
    actual = compute_sha256(model_path)
    if actual != expected:
        raise ModelIntegrityError("Falha de integridade SHA-256 no artefato do modelo antifraude.")

    bundle = joblib.load(model_path)
    return bundle["model"]