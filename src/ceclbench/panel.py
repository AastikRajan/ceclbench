import pandas as pd
import numpy as np

def _age_bucket(age):
    if age <= 3:
        return "1-3"
    elif age <= 6:
        return "4-6"
    elif age <= 12:
        return "7-12"
    elif age <= 18:
        return "13-18"
    elif age <= 24:
        return "19-24"
    elif age <= 36:
        return "25-36"
    elif age <= 48:
        return "37-48"
    else:
        return "49-60"

def loan_month_panel(known, R, max_loans=200_000, seed=0):
    """
    Creates a panel dataset: one row per loan per month of age up to R or event.
    """
    if isinstance(R, str):
        R = pd.Period(R, freq="M")

    df = known.copy()

    if len(df) > max_loans:
        df = df.sample(n=max_loans, random_state=seed)
        weight = len(known) / max_loans
    else:
        weight = 1.0

    df["weight"] = weight

    # Calculate each loan's maximum age to expand up to
    # Minimum of:
    # 1. term_months
    # 2. default_month - issue_month
    # 3. payoff_month - issue_month
    # 4. R - issue_month

    df["R_age"] = (R - df["issue_month"]).apply(lambda x: x.n)

    # Handle NaT for default/payoff
    df["default_age"] = np.nan
    mask = df["default_month"].notna()
    df.loc[mask, "default_age"] = df.loc[mask, "default_month"].array.asi8 - df.loc[mask, "issue_month"].array.asi8

    df["payoff_age"] = np.nan
    mask = df["payoff_month"].notna()
    df.loc[mask, "payoff_age"] = df.loc[mask, "payoff_month"].array.asi8 - df.loc[mask, "issue_month"].array.asi8

    # Min of the 4 conditions
    df["max_age"] = df[["term_months", "R_age", "default_age", "payoff_age"]].min(axis=1, skipna=True).astype(int)

    # Repeat rows for each month of age (1 to max_age)
    df["age"] = df["max_age"].apply(lambda x: list(range(1, max(2, x + 1))) if x >= 1 else [])

    # Only keep loans with max_age >= 1
    panel = df[df["max_age"] >= 1].explode("age")

    # Outcome assignment
    # If this row is the month of default/payoff, it's that event. Else "stay".
    panel["outcome"] = "stay"

    # Default condition: age == default_age
    mask_default = panel["age"] == panel["default_age"]
    panel.loc[mask_default, "outcome"] = "default"

    # Payoff condition: age == payoff_age
    mask_payoff = panel["age"] == panel["payoff_age"]
    panel.loc[mask_payoff, "outcome"] = "payoff"

    # Calculate required features
    panel["age_bucket"] = panel["age"].apply(_age_bucket)

    # State unemployment rate of previous month (a-1) and its change over the 12 months before
    # The calendar month for age (a-1) is issue_month + (a-1)
    # Apply is slow on big dataframes, vectorizing period arithmetic
    im_arr = panel["issue_month"].array
    im_ordinals = im_arr.asi8
    age_arr = panel["age"].values



    prev_ordinals = im_ordinals + age_arr - 1
    panel["prev_month"] = pd.core.arrays.period.PeriodArray(prev_ordinals, dtype=pd.core.dtypes.dtypes.PeriodDtype("M"))

    month_13_ordinals = im_ordinals + age_arr - 13
    panel["month_13"] = pd.core.arrays.period.PeriodArray(month_13_ordinals, dtype=pd.core.dtypes.dtypes.PeriodDtype("M"))



    import ceclbench.macro as c_macro
    macro_flat = c_macro._load_macro().reset_index()

    macro_dict = {}
    for _, row in macro_flat.iterrows():
        macro_dict[(row['state'], row['month'])] = row['unemployment_rate']

    def get_rates(state, m):
        if (state, m) in macro_dict: return macro_dict[(state, m)]
        if ("US", m) in macro_dict: return macro_dict[("US", m)]
        return np.nan

    unemp_rate = []
    unemp_rate_13 = []
    for s, pm, m13 in zip(panel.get("addr_state", ["US"]*len(panel)), panel["prev_month"], panel["month_13"]):
        unemp_rate.append(get_rates(s, pm))
        unemp_rate_13.append(get_rates(s, m13))

    panel["unemp_rate"] = unemp_rate
    panel["unemp_rate_13"] = unemp_rate_13

    panel["unemp_change"] = panel["unemp_rate"] - panel["unemp_rate_13"]
    panel["unemp_change"] = panel["unemp_change"].fillna(0.0)

    # Drop temp cols
    panel = panel.drop(columns=["prev_month", "month_13", "unemp_rate_13"])

    return panel
