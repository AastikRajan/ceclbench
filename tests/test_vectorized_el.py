import pytest
import numpy as np
import pandas as pd
from ceclbench.engine import expected_loss
from ceclbench.models import expected_loss_rows

def test_vectorized_el_vs_engine():
    # The vectorised per-loan loss used by the hazard reserves must equal engine.expected_loss

    np.random.seed(42)
    rows = []

    # 50 random loans
    for i in range(50):
        term = np.random.choice([36, 60])
        m = np.random.randint(0, term - 1)
        funded = np.random.uniform(1000, 35000)
        rate = np.random.choice([0.0, 0.05, 0.10, 0.15])
        lgd = np.random.uniform(0.1, 0.9)

        # generate hazards
        h_def = np.random.uniform(0.001, 0.02, size=term-m)
        h_pay = np.random.uniform(0.01, 0.05, size=term-m)

        # ensure sum < 1
        scale = h_def + h_pay
        mask = scale > 0.99
        h_def[mask] /= (scale[mask] / 0.99)
        h_pay[mask] /= (scale[mask] / 0.99)

        # compute via engine
        from ceclbench.book import scheduled_balance
        def bal_fn(a):
            return scheduled_balance(funded, rate, term, a)

        el_engine = expected_loss(bal_fn, {'default': h_def, 'payoff': h_pay}, lgd, m, term)

        # build dataframe for vectorized check
        for j, a in enumerate(range(m+1, term+1)):
            rows.append({
                "id": i,
                "term_months": term,
                "funded": funded,
                "rate": rate,
                "lgd": lgd,
                "age": a,
                "h_default": h_def[j],
                "h_payoff": h_pay[j],
                "engine_el": el_engine
            })

    df = pd.DataFrame(rows)

    df["el"] = expected_loss_rows(df)

    res = df.groupby("id").agg({
        "el": "sum",
        "engine_el": "first"
    })

    max_diff = np.abs(res["el"] - res["engine_el"]).max()
    assert max_diff < 1e-9

if __name__ == "__main__":
    test_vectorized_el_vs_engine()
