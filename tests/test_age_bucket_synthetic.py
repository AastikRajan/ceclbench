import pytest
import pandas as pd
import numpy as np
from ceclbench.models import BaseModel, _prepare_features, SCORECARD_FEATURES
from ceclbench.panel import loan_month_panel

def test_age_bucket_synthetic():
    rows = []
    np.random.seed(42)
    id_counter = 1

    # 1-3: 0.002, 4-6: 0.006, 7-12: 0.012, 13-18: 0.020, 19-24: 0.015, 25-36: 0.008
    buckets = [
        (1, 3, 0.002), (4, 6, 0.006), (7, 12, 0.012),
        (13, 18, 0.020), (19, 24, 0.015), (25, 36, 0.008)
    ]

    # To make the monthly default chance exactly `p` for the bucket,
    # we can just construct a synthetic panel directly, OR we simulate the survival process.
    # On a synthetic panel (fixed seed) where the monthly default chance depends only on the age bucket... the scorecard's mean predicted default chance per bucket is within 25% of those values.
    # We can just build the panel directly to guarantee the exact hazard rates.

    panel_rows = []

    for start, end, p in buckets:
        # We just want the panel to have a default rate of `p` in this bucket.
        # We can create exactly N rows for this bucket, where p*N are defaults and (1-p)*N are stays.
        for _ in range(int(10000 * p)):
            panel_rows.append({
                "id": id_counter, "age": start, "age_bucket": f"{start}-{end}" if end <= 36 else "49-60", "outcome": "default",
                "term_months": 36, "grade": "A", "rate": 0.1, "fico_range_low": 700, "annual_inc": 50000.0, "dti": 15.0, "funded": 1000.0, "weight": 1.0, "issue_month": pd.Period("2015-01", "M")
            })
            id_counter += 1
        for _ in range(int(10000 * (1 - p))):
            panel_rows.append({
                "id": id_counter, "age": start, "age_bucket": f"{start}-{end}" if end <= 36 else "49-60", "outcome": "stay",
                "term_months": 36, "grade": "A", "rate": 0.1, "fico_range_low": 700, "annual_inc": 50000.0, "dti": 15.0, "funded": 1000.0, "weight": 1.0, "issue_month": pd.Period("2015-01", "M")
            })
            id_counter += 1

    panel = pd.DataFrame(panel_rows)

    def map_bucket(s, e):
        if e <= 3: return "1-3"
        elif e <= 6: return "4-6"
        elif e <= 12: return "7-12"
        elif e <= 18: return "13-18"
        elif e <= 24: return "19-24"
        else: return "25-36"

    panel["age_bucket"] = [map_bucket(start, end) for start, end, p in buckets for _ in range(10000)]
    panel["log_inc"] = np.log1p(50000.0)

    from ceclbench.models import fit_encoders, BaseModel, _prepare_features, SCORECARD_FEATURES
    fit_encoders(panel)
    panel = _prepare_features(panel)

    for f in SCORECARD_FEATURES:
        if f not in panel.columns:
            panel[f] = 0.0

    X = panel[SCORECARD_FEATURES]
    model = BaseModel(SCORECARD_FEATURES, "lr")
    model.fit(panel)

    probs = model.predict_proba(X)[:, 1]
    panel["pred"] = probs

    # check mean predicted default chance per bucket
    means = panel.groupby("age_bucket")["pred"].mean()
    print("MEANS:")
    print(means)

    bucket_map = {"1-3": 0.002, "4-6": 0.006, "7-12": 0.012, "13-18": 0.020, "19-24": 0.015, "25-36": 0.008}
    failed = False
    for b, target in bucket_map.items():
        val = means[b]
        if not (0.75 * target <= val <= 1.25 * target):
            failed = True
            print(f"Bucket {b} failed: {val} not in 25% of {target}")

    assert not failed

if __name__ == "__main__":
    test_age_bucket_synthetic()
