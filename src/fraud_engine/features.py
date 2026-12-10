from datetime import UTC, datetime

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "log_amount",
    "tx_count_1h",
    "tx_count_24h",
    "amount_sum_1h",
    "amount_to_user_mean_ratio",
    "amount_zscore",
    "seconds_since_last_tx",
    "is_new_device",
    "is_new_country",
    "is_off_hours",
]


def _ensure_utc(ts: object) -> datetime:
    if isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    elif isinstance(ts, datetime):
        dt = ts
    else:
        dt = datetime.fromisoformat(str(ts))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def extract_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula atributos comportamentais usando exclusivamente eventos passados da conta."""
    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    work = df.copy()
    work["orig_pos"] = np.arange(len(work))
    work["dt_utc"] = work["timestamp"].apply(_ensure_utc)
    work = work.sort_values(["account_id", "dt_utc", "orig_pos"]).reset_index(drop=True)

    output_rows: list[dict[str, float | int]] = []

    for _, group in work.groupby("account_id", sort=False):
        past_times: list[datetime] = []
        past_amounts: list[float] = []
        seen_devices: set[str] = set()
        seen_countries: set[str] = set()

        for row in group.itertuples(index=False):
            curr_dt: datetime = row.dt_utc
            amount = float(row.amount)
            device_id = str(row.device_id)
            country = str(row.country)

            tx_1h = 0
            tx_24h = 0
            sum_1h = 0.0

            for p_dt, p_amt in zip(reversed(past_times), reversed(past_amounts), strict=True):
                delta_sec = (curr_dt - p_dt).total_seconds()
                if delta_sec <= 0:
                    continue
                if delta_sec <= 3600:
                    tx_1h += 1
                    sum_1h += p_amt
                if delta_sec <= 86400:
                    tx_24h += 1
                else:
                    break

            if past_amounts:
                hist_mean = float(np.mean(past_amounts))
                hist_std = float(np.std(past_amounts))
                amt_ratio = amount / max(hist_mean, 1.0)
                amt_zscore = (amount - hist_mean) / max(hist_std, 10.0)
                sec_since_last = max((curr_dt - past_times[-1]).total_seconds(), 0.0)
                is_new_device = 0.0 if device_id in seen_devices else 1.0
                is_new_country = 0.0 if country in seen_countries else 1.0
            else:
                amt_ratio = 1.0
                amt_zscore = 0.0
                sec_since_last = 86400.0
                is_new_device = 0.0
                is_new_country = 0.0

            is_off_hours = 1.0 if (0 <= curr_dt.hour < 6) else 0.0

            output_rows.append(
                {
                    "orig_pos": int(row.orig_pos),
                    "log_amount": round(float(np.log1p(max(amount, 0.0))), 6),
                    "tx_count_1h": float(tx_1h),
                    "tx_count_24h": float(tx_24h),
                    "amount_sum_1h": round(sum_1h, 4),
                    "amount_to_user_mean_ratio": round(amt_ratio, 4),
                    "amount_zscore": round(amt_zscore, 4),
                    "seconds_since_last_tx": round(min(sec_since_last, 86400.0), 2),
                    "is_new_device": is_new_device,
                    "is_new_country": is_new_country,
                    "is_off_hours": is_off_hours,
                }
            )

            past_times.append(curr_dt)
            past_amounts.append(amount)
            seen_devices.add(device_id)
            seen_countries.add(country)

    result_df = pd.DataFrame(output_rows).sort_values("orig_pos").reset_index(drop=True)
    return result_df[FEATURE_COLUMNS]