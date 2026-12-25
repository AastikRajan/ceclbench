import numpy as np
import pandas as pd

def lgd_by_grade(known, R):
    """
    Returns a dictionary of LGD by grade.
    LGD = sum(net_loss) / sum(scheduled_balance_before_default)
    For defaulted loans known at R.
    Clipped to [0, 1].
    Grade with < 30 defaults falls back to pooled value.
    """
    if isinstance(R, str):
        R = pd.Period(R, freq="M")

    # Get defaulted loans known at R
    defaults = known[known["default_month"].notna() & (known["default_month"] <= R)].copy()

    if len(defaults) == 0:
        return {"pooled": 0.5} # Fallback if no defaults at all

    from ceclbench.book import scheduled_balance

    # Calculate scheduled balance at the month before default
    # months_on_book before default is default_month - issue_month - 1
    months_before_default = (defaults["default_month"] - defaults["issue_month"]).apply(lambda x: x.n) - 1
    # ensure non-negative
    months_before_default = np.maximum(0, months_before_default)

    defaults["bal_before_default"] = scheduled_balance(
        defaults["funded"].values,
        defaults["rate"].values,
        defaults["term_months"].values,
        months_before_default.values
    )

    pooled_loss = defaults["net_loss"].sum()
    pooled_bal = defaults["bal_before_default"].sum()
    pooled_lgd = np.clip(pooled_loss / pooled_bal, 0.0, 1.0) if pooled_bal > 0 else 0.5

    lgd_dict = {"pooled": pooled_lgd}

    for grade, group in defaults.groupby("grade"):
        if len(group) >= 30:
            g_loss = group["net_loss"].sum()
            g_bal = group["bal_before_default"].sum()
            g_lgd = np.clip(g_loss / g_bal, 0.0, 1.0) if g_bal > 0 else pooled_lgd
            lgd_dict[grade] = g_lgd

    # For grades not in dict, they will fall back to pooled_lgd when used
    return lgd_dict

def expected_loss(balance_fn, hazards, lgd, m, term):
    """
    Computes per-loan expected loss for future months.
    For a loan alive after m months:
    sum_{a=m+1..term} S * h_default(a) * lgd * balance(a-1)

    Where S starts at 1 and is multiplied by (1 - h_default(a) - h_payoff(a)) after each month.

    balance_fn: callable that takes month a (from 1 to term) and returns balance(a)
    hazards: dataframe or dictionary of arrays with 'default' and 'payoff' arrays of length (term - m)
    """
    S = 1.0
    el = 0.0

    h_default = hazards['default']
    h_payoff = hazards['payoff']

    # h_default and h_payoff are arrays of probabilities for months m+1 to term
    # length should be term - m

    for i, a in enumerate(range(m + 1, term + 1)):
        # We need balance(a-1)
        bal_prev = balance_fn(a - 1)

        hd = h_default[i]
        hp = h_payoff[i]

        # S * h_default(a) * lgd * balance(a-1)
        el += S * hd * lgd * bal_prev

        # update S AFTER the month
        S = S * (1.0 - hd - hp)

    return el

def process_open_loans_chunked(open_loans, known, R, model_predict_fn, macro_mode="none"):
    """
    Process open loans in chunks of 100,000 for memory efficiency.
    Returns reserve dataframe.
    """
    chunk_size = 100_000

    # Get LGDs
    lgds = lgd_by_grade(known, R)

    # Pre-calculate macro path if needed
    if macro_mode != "none":
        from ceclbench.macro import path_after
        # We need paths for all states in the open loans
        states = open_loans["addr_state"].unique() if "addr_state" in open_loans.columns else ["US"]
        paths = {}
        for s in states:
            paths[s] = path_after(R, s, perfect_foresight=(macro_mode == "perfect_foresight"))

        # Fallback for states not in data
        us_path = path_after(R, "US", perfect_foresight=(macro_mode == "perfect_foresight"))

    results = []

    for i in range(0, len(open_loans), chunk_size):
        chunk = open_loans.iloc[i:i+chunk_size].copy()

        # We need to construct a panel for the future months of these open loans
        # to run predict_proba on them, then aggregate by loan.

        chunk_results = model_predict_fn(chunk, lgds, paths if macro_mode != "none" else None, us_path if macro_mode != "none" else None)
        results.append(chunk_results)

    if not results:
        return pd.DataFrame(columns=["term_months", "grade", "vintage", "reserve", "extrapolated_ages"])

    # Combine chunks
    res_df = pd.concat(results, ignore_index=True)

    # Aggregate to match vintage output: segment, vintage, reserve, extrapolated_ages
    # grouping by term_months, grade, vintage
    agg = res_df.groupby(["term_months", "grade", "vintage"], as_index=False).agg({
        "reserve": "sum"
    })
    agg["extrapolated_ages"] = 0
    return agg
