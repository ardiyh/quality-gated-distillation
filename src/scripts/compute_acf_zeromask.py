"""Compute ACF of zero-mask at dominant cycle lag for each energy dataset."""
import sys, os, csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_traffic_data

DATASETS_LAG = {
    "sdwpf":     144,   # 10-min × 24h
    "solar-al":  144,   # 10-min × 24h  (local reference: ACF_1d=+0.965)
    "opsd-wind":  24,   # hourly × 24h
    "ecl":        24,   # hourly × 24h
    "acn-ev":    288,   # 5-min × 24h
}
THRESHOLD = 0.1


def acf_at_lag(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    var = (x * x).mean()
    if var < 1e-12:
        return 0.0
    return float((x[:-lag] * x[lag:]).mean() / var)


rows = []
for ds_key, lag in DATASETS_LAG.items():
    data, *_ = load_traffic_data(ds_key)
    arr = data.numpy() if hasattr(data, "numpy") else np.array(data)
    y = arr[..., 0] if arr.ndim == 3 else arr  # [T, N]
    abs_y = np.abs(y)
    thresh = THRESHOLD * abs_y.mean()
    zero_mask = (abs_y < thresh).mean(axis=1).astype(float)  # [T]
    acf_1d = acf_at_lag(zero_mask, lag)
    sparse_pct = float(zero_mask.mean() * 100)
    rule = "APPLICABLE" if acf_1d >= 0.5 else "DISABLE_AT-KD"
    print(f"{ds_key:<12}  sparse={sparse_pct:5.1f}%  ACF_1d={acf_1d:+.3f}  {rule}")
    rows.append({
        "dataset": ds_key,
        "sparse_pct": round(sparse_pct, 2),
        "acf_1d": round(acf_1d, 4),
        "rule": rule,
        "lag_used": lag,
    })

out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "acf_zeromask.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["dataset", "sparse_pct", "acf_1d", "rule", "lag_used"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {out_path}")
