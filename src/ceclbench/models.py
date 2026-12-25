import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

from ceclbench.panel import loan_month_panel
from ceclbench.engine import lgd_by_grade, expected_loss, process_open_loans_chunked
from ceclbench.book import scheduled_balance

# Features to use
SCORECARD_FEATURES = [
    "term_months", "rate", "fico_range_low", "log_inc",
    "dti", "revol_util_float", "emp_length_int",
    "grade_enc", "home_ownership_enc", "purpose_enc", "verification_status_enc",
    "age_bucket_enc"
]

MACRO_FEATURES = SCORECARD_FEATURES + ["unemp_rate", "unemp_change"]

CAT_COLS = ["grade", "home_ownership", "purpose", "verification_status", "age_bucket"]
CAT_LEVELS = {}

def fit_encoders(df):
    global CAT_LEVELS
    for c in CAT_COLS:
        if c in df.columns:
            CAT_LEVELS[c] = sorted(list(df[c].dropna().unique()))
        else:
            CAT_LEVELS[c] = []

def _prepare_features(df):
    """Encodes basic numeric features and prepares categories for gbm."""
    df = df.copy()

    if "revol_util" in df.columns and df["revol_util"].dtype == object:
        df["revol_util_float"] = df["revol_util"].str.rstrip("%").astype(float) / 100.0
    elif "revol_util" in df.columns:
        df["revol_util_float"] = df["revol_util"]
    else:
        df["revol_util_float"] = 0.0

    if "annual_inc" in df.columns:
        df["log_inc"] = np.log1p(df["annual_inc"])

    if "emp_length" in df.columns:
        df["emp_length_int"] = df["emp_length"].str.extract(r"(\d+)").astype(float).fillna(0.0)
    else:
        df["emp_length_int"] = 0.0

    for c in CAT_COLS:
        if c in df.columns and c in CAT_LEVELS:
            import pandas as pd
            cat_type = pd.CategoricalDtype(categories=CAT_LEVELS[c], ordered=True)
            df[c + "_enc"] = df[c].astype(cat_type).cat.codes
        else:
            df[c + "_enc"] = -1

    df = df.fillna(0.0)
    return df

class BaseModel:
    def __init__(self, features, model_type="lr"):
        self.features = features
        self.model_type = model_type
        if model_type == "lr":
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(solver="lbfgs", max_iter=2000)

            # LR needs OHE and Scaler
            from sklearn.compose import ColumnTransformer
            from sklearn.preprocessing import OneHotEncoder, StandardScaler

            # which features are cat vs num?
            cat_features = [f for f in features if f.endswith("_enc")]
            num_features = [f for f in features if not f.endswith("_enc")]

            self.preprocessor = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
                ("num", StandardScaler(), num_features)
            ])

        elif model_type == "gbm":
            self.params = {
                "objective": "multiclass",
                "num_class": 3,
                "num_leaves": 31,
                "learning_rate": 0.05,
                "min_data_in_leaf": 200,
                "seed": 0,
                "verbose": -1,
                "n_jobs": -1
            }

    def fit(self, panel):
        X = panel[self.features]
        y = panel["outcome"].map({"stay": 0, "default": 1, "payoff": 2}).fillna(0).astype(int)

        if self.model_type == "lr":
            X_trans = self.preprocessor.fit_transform(X)
            self.model.fit(X_trans, y, sample_weight=panel["weight"])
        elif self.model_type == "gbm":
            import lightgbm as lgb
            cat_features = [f for f in self.features if f.endswith("_enc")]
            dtrain = lgb.Dataset(X, label=y, weight=panel["weight"], categorical_feature=cat_features)
            self.model = lgb.train(self.params, dtrain, num_boost_round=300)

    def predict_proba(self, X):
        if self.model_type == "lr":
            X_trans = self.preprocessor.transform(X)
            return self.model.predict_proba(X_trans)
        elif self.model_type == "gbm":
            return self.model.predict(X)


def _build_future_panel(chunk, R, paths, us_path):
    """
    Builds a panel of future months for the open loans chunk using numpy vectorization.
    """
    import numpy as np

    # Calculate m and remaining months
    # chunk["issue_month"] is Period[M]. We can use asi8 to get ordinals.
    R_ordinal = R.ordinal
    issue_ordinals = chunk["issue_month"].array.asi8

    m_arr = R_ordinal - issue_ordinals
    term_arr = chunk["term_months"].values

    # Valid loans: m < term
    valid_mask = m_arr < term_arr
    if not valid_mask.any():
        return pd.DataFrame()

    chunk_valid = chunk[valid_mask].copy()
    m_valid = m_arr[valid_mask]
    term_valid = term_arr[valid_mask]

    # Months remaining for each loan
    rem_months = term_valid - m_valid

    # Repeat indices
    repeats = rem_months
    idx_repeated = np.repeat(chunk_valid.index, repeats)

    future_panel = chunk_valid.loc[idx_repeated].copy()

    # Build age array
    # For each loan, age goes from m+1 to term
    # We can create a sequence array
    # Cumulative sum of repeats gives start indices
    start_idx = np.zeros(len(repeats), dtype=int)
    start_idx[1:] = np.cumsum(repeats)[:-1]

    # Create sequence 0, 1, 2... for each group

    offsets = np.ones(len(future_panel), dtype=int)
    if len(repeats) > 1:
        offsets[start_idx[1:]] = 1 - repeats[:-1]
    seq = np.cumsum(offsets)
 # This gives 1, 2, 3... for each loan

    m_repeated = np.repeat(m_valid, repeats)
    age_arr = m_repeated + seq

    future_panel["age"] = age_arr

    # Age buckets
    def map_buckets_vec(ages):
        res = np.empty(len(ages), dtype=object)
        res[ages <= 3] = "1-3"
        res[(ages > 3) & (ages <= 6)] = "4-6"
        res[(ages > 6) & (ages <= 12)] = "7-12"
        res[(ages > 12) & (ages <= 18)] = "13-18"
        res[(ages > 18) & (ages <= 24)] = "19-24"
        res[(ages > 24) & (ages <= 36)] = "25-36"
        res[(ages > 36) & (ages <= 48)] = "37-48"
        res[ages > 48] = "49-60"
        return res

    future_panel["age_bucket"] = map_buckets_vec(age_arr)

    # Macro variables
    if paths is not None:
        import ceclbench.macro as c_macro
        _macro_df = c_macro._load_macro()

        # future_panel has "addr_state"
        states = future_panel.get("addr_state", pd.Series(["US"]*len(future_panel), index=future_panel.index)).values

        # We need rates_at_R
        rates_R = {}
        for s in np.unique(states):
            try:
                rates_R[s] = _macro_df.loc[(s, R), "unemployment_rate"]
            except KeyError:
                try:
                    rates_R[s] = _macro_df.loc[("US", R), "unemployment_rate"]
                except KeyError:
                    rates_R[s] = 5.0

        # Extract the actual rates via vectorized logic
        # offset from R for a-1:
        offset_prev = seq - 1
        # offset from R for a-13:
        offset_13 = seq - 13

        # We need arrays for prev_rate and rate_13
        prev_rates = np.zeros(len(future_panel))
        rate_13s = np.zeros(len(future_panel))

        # To do this efficiently, we can iterate over unique states
        for s in np.unique(states):
            mask = states == s
            path = paths.get(s, us_path)

            # rate at R
            r_at_R = rates_R.get(s, 5.0)

            # offsets
            off_p = offset_prev[mask]

            # map offsets to path values
            # path is a pd.Series indexed by 1, 2...
            # if offset == 0 -> r_at_R
            # if offset > 0 -> path

            # Create a lookup array for path up to max offset
            max_off = max(off_p.max() if len(off_p) > 0 else 0, offset_13[mask].max() if len(offset_13[mask]) > 0 else 0)
            if max_off < 0: max_off = 0

            lookup = np.zeros(max_off + 1)
            lookup[0] = r_at_R
            for i in range(1, max_off + 1):
                if i in path.index:
                    lookup[i] = path.loc[i]
                else:
                    lookup[i] = path.iloc[-1] if len(path) > 0 else 5.0

            # For prev_rates
            if len(off_p) > 0:
                prev_rates[mask] = lookup[off_p]

            # For rate_13s
            off_13 = offset_13[mask]
            mask_13_pos = off_13 > 0
            mask_13_neg = off_13 <= 0

            # positive offsets -> use lookup
            r13_temp = np.zeros(len(off_13))
            r13_temp[mask_13_pos] = lookup[off_13[mask_13_pos]]

            # negative/zero offsets -> historical data
            # month is R + off_13
            # We can lookup historical using ordinals


            if mask_13_neg.any():
                hist_ordinals = R_ordinal + off_13[mask_13_neg]

                global _MACRO_ORD_DICT
                try:
                    md = _MACRO_ORD_DICT
                except NameError:
                    _macro_flat = _macro_df.reset_index()
                    _MACRO_ORD_DICT = {
                        (row['state'], row['month'].ordinal): row['unemployment_rate']
                        for _, row in _macro_flat.iterrows()
                    }
                    md = _MACRO_ORD_DICT


                # Look up each distinct month once
                uniq_ords, inv = np.unique(hist_ordinals, return_inverse=True)
                uniq_rates = np.array([md.get((s, o), md.get(("US", o), 5.0)) for o in uniq_ords])
                r13_temp[mask_13_neg] = uniq_rates[inv]

            rate_13s[mask] = r13_temp

        future_panel["unemp_rate"] = prev_rates
        future_panel["unemp_change"] = prev_rates - rate_13s

    return future_panel


def expected_loss_rows(fp):
    """
    Expected loss of each future loan-month, vectorised: the per-loan sum equals engine.expected_loss.
    fp holds id, age, h_default, h_payoff, lgd, funded, rate, term_months, rows ordered by age within each id.
    survival = cumulative product of (1 - h_default - h_payoff), shifted by one month inside each loan;
    loss = survival * h_default * lgd * balance(a-1).
    """
    bal_prev = scheduled_balance(
        fp["funded"].values,
        fp["rate"].values,
        fp["term_months"].values,
        fp["age"].values - 1
    )
    surv = (1.0 - fp["h_default"] - fp["h_payoff"]).groupby(fp["id"]).cumprod()
    S = surv.groupby(fp["id"]).shift(1).fillna(1.0)
    return S * fp["h_default"] * fp["lgd"] * bal_prev


def _predict_chunk(chunk, lgds, paths, us_path, model, R, features):
    future_panel = _build_future_panel(chunk, R, paths, us_path)
    if future_panel.empty:
        return pd.DataFrame(columns=["term_months", "grade", "vintage", "reserve"])

    future_panel = _prepare_features(future_panel)

    X = future_panel[features]
    probs = model.predict_proba(X)

    # 0=stay, 1=default, 2=payoff
    future_panel["h_default"] = probs[:, 1]
    future_panel["h_payoff"] = probs[:, 2]

    # Compute LGD
    def get_lgd(grade):
        return lgds.get(grade, lgds.get("pooled", 0.5))

    # map lgd
    future_panel["lgd"] = future_panel["grade"].map(get_lgd).fillna(lgds.get("pooled", 0.5))

    future_panel["el"] = expected_loss_rows(future_panel)

    res = future_panel.groupby("id").agg({
        "term_months": "first",
        "grade": "first",
        "issue_month": "first",
        "el": "sum"
    }).rename(columns={"issue_month": "vintage", "el": "reserve"})

    return res.reset_index(drop=True)


def reserve(known, R, method):
    """
    Computes reserve using specified method.
    method: "scorecard", "macro_hazard", "macro_hazard_foresight", "gbm_hazard"
    """
    panel = loan_month_panel(known, R)
    fit_encoders(panel)
    panel = _prepare_features(panel)

    if method == "scorecard":
        features = SCORECARD_FEATURES
        model = BaseModel(features, "lr")
        macro_mode = "none"
    elif method == "macro_hazard":
        features = MACRO_FEATURES
        model = BaseModel(features, "lr")
        macro_mode = "standard"
    elif method == "macro_hazard_foresight":
        features = MACRO_FEATURES
        model = BaseModel(features, "lr")
        macro_mode = "perfect_foresight"
    elif method == "gbm_hazard":
        features = MACRO_FEATURES
        model = BaseModel(features, "gbm")
        macro_mode = "standard"
    else:
        raise ValueError(f"Unknown method {method}")

    model.fit(panel)

    open_loans = known[known["state"] == "open"] if "state" in known.columns else known

    if len(open_loans) == 0:
        return pd.DataFrame(columns=["term_months", "grade", "vintage", "reserve", "extrapolated_ages"])

    def predict_fn(chunk, lgds, paths, us_path):
        return _predict_chunk(chunk, lgds, paths, us_path, model, R, features)

    return process_open_loans_chunked(open_loans, known, R, predict_fn, macro_mode)
