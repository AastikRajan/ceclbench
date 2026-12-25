import pandas as pd
import numpy as np
from pathlib import Path

_macro_df = None

def _load_macro():
    global _macro_df
    if _macro_df is None:
        path = Path(__file__).parent.parent.parent / "macro" / "state_unemployment.csv"
        df = pd.read_csv(path)
        df["month"] = pd.to_datetime(df["month"]).dt.to_period("M")
        _macro_df = df.sort_values(["state", "month"]).set_index(["state", "month"])
    return _macro_df

def rate(state, month):
    """
    Returns the unemployment rate for a given state and month.
    Falls back to 'US' if the state is missing.
    """
    _load_macro()
    if isinstance(month, str):
        month = pd.Period(month, freq="M")

    try:
        return _macro_df.loc[(state, month), "unemployment_rate"]
    except KeyError:
        return _macro_df.loc[("US", month), "unemployment_rate"]

def path_after(R, state, perfect_foresight=False):
    """
    Calculates the assumed unemployment rate path after month R.
    Returns a pandas Series indexed by month offset (1, 2, ...).
    """
    _load_macro()
    if isinstance(R, str):
        R = pd.Period(R, freq="M")

    try:
        state_data = _macro_df.loc[state]
    except KeyError:
        state_data = _macro_df.loc["US"]

    if perfect_foresight:
        future_data = state_data[state_data.index > R]
        if future_data.empty:
            return pd.Series(dtype=float)

        future_rates = future_data["unemployment_rate"].values
        offsets = np.arange(1, len(future_rates) + 1)
        return pd.Series(future_rates, index=offsets)

    past_data = state_data[state_data.index <= R]
    if past_data.empty:
        raise ValueError(f"No unemployment data for state {state} up to {R}")

    rate_at_R = past_data.iloc[-1]["unemployment_rate"]

    last_120 = past_data.tail(120)
    mean_120 = last_120["unemployment_rate"].mean()

    max_months = 60

    offsets = np.arange(1, max_months + 1)
    rates = np.zeros(max_months)

    rates[0:12] = rate_at_R

    for m in range(13, 25):
        if m <= max_months:
            rates[m-1] = rate_at_R + (m - 12) * (mean_120 - rate_at_R) / 12.0

    if max_months > 24:
        rates[24:] = mean_120

    return pd.Series(rates, index=offsets)
