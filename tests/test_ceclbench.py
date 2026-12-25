import pytest
import pandas as pd
import numpy as np

from ceclbench.data import load_loans
from ceclbench.book import scheduled_balance, known_at, book_at
from ceclbench.vintage import reserve

FIXTURE_PATH = "tests/fixtures/loans_synthetic.csv"

def _loans_csv(tmp_path, *changes):
    """The first synthetic loan, once per set of changed columns."""
    first = pd.read_csv(FIXTURE_PATH).iloc[0].to_dict()
    path = tmp_path / "loans.csv"
    pd.DataFrame([{**first, "id": i, **c} for i, c in enumerate(changes, 1)]).to_csv(path, index=False)
    return path


def test_synthetic_file_loads():
    df = load_loans(FIXTURE_PATH)
    assert len(df) == 3000
    assert df["term_months"].isin([36, 60]).all()
    assert not df["status"].str.startswith("Does not meet").any()
    assert df["status"].isin(["Charged Off", "Fully Paid", "Current"]).all()


def test_outcome_months_and_net_loss(tmp_path):
    money = dict(funded_amnt=10000.0, total_rec_prncp=4000.0, recoveries=500.0, collection_recovery_fee=90.0)
    df = load_loans(_loans_csv(
        tmp_path,
        dict(money, loan_status="Charged Off", issue_d="Jan-2016", last_pymnt_d="Dec-2017"),
        dict(money, loan_status="Charged Off", issue_d="Jul-2019", last_pymnt_d=None, total_rec_prncp=0.0),
        dict(money, loan_status="Fully Paid", issue_d="Jul-2016", last_pymnt_d="Sep-2017", total_rec_prncp=10000.0),
    )).set_index("id")

    # defaulted: the month after the last payment; loss = 10000 - 4000 - (500 - 90)
    assert df.loc[1, "default_month"] == pd.Period("2018-01", "M")
    assert round(df.loc[1, "net_loss"], 2) == 5590.00
    # defaulted without ever paying: the month after issue
    assert df.loc[2, "default_month"] == pd.Period("2019-08", "M")
    assert round(df.loc[2, "net_loss"], 2) == 9590.00
    # paid off: no loss
    assert df.loc[3, "payoff_month"] == pd.Period("2017-09", "M")
    assert df.loc[3, "net_loss"] == 0.0


def test_scheduled_balance():
    # scheduled_balance(10000, 0.12, 36, 12) == 7055.84
    bal = scheduled_balance(10000, 0.12, 36, 12)
    assert round(bal, 2) == 7055.84
    
    # months_on_book 36 or more -> 0
    assert scheduled_balance(10000, 0.12, 36, 36) == 0.0
    assert scheduled_balance(10000, 0.12, 36, 37) == 0.0

def test_vintage_worked_example():
    data = {
        'term_months': [3, 3, 3, 3, 3],
        'grade': ['A', 'A', 'A', 'A', 'A'],
        'issue_month': [pd.Period('2015-01', 'M'), pd.Period('2015-01', 'M'), pd.Period('2015-02', 'M'), pd.Period('2015-02', 'M'), pd.Period('2015-04', 'M')],
        'default_month': [pd.Period('2015-02', 'M'), pd.Period('2015-03', 'M'), pd.Period('2015-03', 'M'), pd.NaT, pd.NaT],
        'funded': [500, 500, 1000, 1000, 1000],
        'net_loss': [10, 20, 40, 0, 0]
    }
    df = pd.DataFrame(data)
    res = reserve(df, pd.Period('2015-04', 'M'), segment=['term_months', 'grade'], min_exposure=0)
    
    total_reserve = res['reserve'].sum()
    assert abs(total_reserve - (70/3)) < 1e-9
    
    v2015_02 = res[res["vintage"] == pd.Period('2015-02', 'M')]
    assert len(v2015_02) > 0
    assert v2015_02['reserve'].iloc[0] == 0.0

def test_look_ahead():
    # on the fixture, change every outcome after R (multiply net_loss by 10 and move default_month to OBS_END for loans defaulting after R)
    # reserve at R identical to 1e-9.
    R = pd.Period("2015-12", "M")
    
    df1 = load_loans(FIXTURE_PATH).head(50)
    known1 = known_at(df1, R)
    res1 = reserve(known1, R, segment=["term_months", "grade"], min_exposure=1e6)
    r1 = res1["reserve"].sum()
    
    # Mutate outcomes after R
    df2 = df1.copy()
    mask = df2["default_month"].notna() & (df2["default_month"] > R)
    df2.loc[mask, "net_loss"] *= 10
    from ceclbench.data import OBS_END
    df2.loc[mask, "default_month"] = OBS_END
    
    known2 = known_at(df2, R)
    res2 = reserve(known2, R, segment=["term_months", "grade"], min_exposure=1e6)
    r2 = res2["reserve"].sum()
    
    assert abs(r1 - r2) < 1e-9

def generate_synthetic_book():
    vintages = pd.period_range("2017-01", "2018-12", freq="M")
    
    rows = []
    id_counter = 1
    
    for v in vintages:
        for age in range(1, 11):
            funded = 1000
            net_loss = 100
            
            rows.append({
                "id": id_counter,
                "term_months": 12,
                "grade": "A",
                "issue_month": v,
                "default_month": v + age,
                "payoff_month": pd.NaT,
                "funded": funded,
                "net_loss": net_loss
            })
            id_counter += 1
            
        for _ in range(90):
            rows.append({
                "id": id_counter,
                "term_months": 12,
                "grade": "A",
                "issue_month": v,
                "default_month": pd.NaT,
                "payoff_month": v + 12,
                "funded": 1000,
                "net_loss": 0.0
            })
            id_counter += 1
            
    return pd.DataFrame(rows)

def test_controls():
    df = generate_synthetic_book()
    R = pd.Period("2018-08", "M")
    
    # Positive control: every vintage follows the same loss curve
    known = known_at(df, R)
    res_df = reserve(known, R, segment=["term_months", "grade"], min_exposure=0)
    total_reserve = res_df["reserve"].sum()
    
    # Actual losses for loans issued <= R that default > R
    issued_by_R = df[df["issue_month"] <= R]
    defaulted_after_R = issued_by_R[issued_by_R["default_month"].notna() & (issued_by_R["default_month"] > R)]
    actual = defaulted_after_R["net_loss"].sum()
    
    error = total_reserve - actual
    
    # positive control
    assert abs(error) / actual < 0.05
    
    # Negative control: losses at ages after R doubled for every vintage
    df_neg = df.copy()
    mask = df_neg["default_month"].notna() & (df_neg["default_month"] > R)
    df_neg.loc[mask, "net_loss"] *= 2.0
    
    known_neg = known_at(df_neg, R)
    res_df_neg = reserve(known_neg, R, segment=["term_months", "grade"], min_exposure=0)
    total_reserve_neg = res_df_neg["reserve"].sum()
    
    issued_by_R_neg = df_neg[df_neg["issue_month"] <= R]
    defaulted_after_R_neg = issued_by_R_neg[issued_by_R_neg["default_month"].notna() & (issued_by_R_neg["default_month"] > R)]
    actual_neg = defaulted_after_R_neg["net_loss"].sum()
    
    error_neg = total_reserve_neg - actual_neg
    
    # error < 0 (the reserve is short)
    assert error_neg < 0

def test_backtest_refusal():
    # the backtest refuses 36-month loans at 2017-12 without --allow-incomplete.
    from ceclbench import backtest
    with pytest.raises(SystemExit) as stop:
        backtest.main(["--data", FIXTURE_PATH, "--dates", "36:2017-12"])
    assert stop.value.code == 1
    backtest.main(["--data", FIXTURE_PATH, "--dates", "36:2017-12", "--allow-incomplete"])


def _one_loan_csv(tmp_path, **changes):
    row = pd.read_csv(FIXTURE_PATH).iloc[[0]].copy()
    for key, value in changes.items():
        row[key] = value
    path = tmp_path / "one.csv"
    row.to_csv(path, index=False)
    return path


def test_parsing_strings(tmp_path):
    path = _one_loan_csv(tmp_path, term=" 36 months", int_rate="10.65%",
                         loan_status="Does not meet the credit policy. Status:Fully Paid")
    row = load_loans(path).iloc[0]
    assert row["term_months"] == 36
    assert abs(row["rate"] - 0.1065) < 1e-12
    assert row["status"] == "Fully Paid"


def test_section_header_row_is_dropped(tmp_path):
    good = pd.read_csv(FIXTURE_PATH).iloc[[0]]
    junk = pd.DataFrame({"id": ["Loans that do not meet the credit policy"]})
    path = tmp_path / "two.csv"
    pd.concat([good, junk], ignore_index=True).to_csv(path, index=False)
    assert len(load_loans(path)) == 1


def test_default_after_scheduled_end_counts_at_last_age():
    # term 3; vintage 2015-01 has a loan defaulting at age 4 (after its last scheduled payment)
    df = pd.DataFrame({
        "term_months": [3, 3],
        "grade": ["A", "A"],
        "issue_month": [pd.Period("2015-01", "M"), pd.Period("2015-06", "M")],
        "default_month": [pd.Period("2015-05", "M"), pd.NaT],
        "funded": [1000, 1000],
        "net_loss": [30, 0],
    })
    res = reserve(df, pd.Period("2015-06", "M"), segment=["term_months", "grade"], min_exposure=0)
    # r(3) = 30 / 1000; vintage 2015-06 is at age 0, so its reserve = 1000 * (0 + 0 + 0.03) = 30
    assert abs(res["reserve"].sum() - 30.0) < 1e-9

def test_engine():
    import numpy as np
    from ceclbench.engine import expected_loss

    def bal_fn(a):
        bals = [3000, 2000, 1000, 0]
        return bals[a]

    hazards = {
        'default': np.array([0.01, 0.01, 0.01]),
        'payoff': np.array([0.02, 0.02, 0.02])
    }

    # m=0
    el0 = expected_loss(bal_fn, hazards, 0.5, 0, 3)
    assert abs(el0 - 29.4045) < 1e-9

    hazards_m1 = {
        'default': np.array([0.01, 0.01]),
        'payoff': np.array([0.02, 0.02])
    }
    # m=1
    el1 = expected_loss(bal_fn, hazards_m1, 0.5, 1, 3)
    assert abs(el1 - 14.85) < 1e-9

def test_scheduled_balance_zero_rate():
    from ceclbench.book import scheduled_balance
    assert abs(scheduled_balance(3000, 0.0, 3, 1) - 2000.0) < 1e-9

def test_lgd():
    from ceclbench.engine import lgd_by_grade
    import pandas as pd
    import numpy as np

    rows = []
    # 30 A defaults (to trigger segment specific LGD)
    # Two defaulted grade-A loans with net_loss 500 and 1500 on balances 1000 and 2000 -> 0.666667
    rows.append({"id": 1, "grade": "A", "issue_month": pd.Period("2015-01", "M"), "default_month": pd.Period("2015-02", "M"), "funded": 1000.0, "rate": 0.0, "term_months": 36, "net_loss": 500.0})
    rows.append({"id": 2, "grade": "A", "issue_month": pd.Period("2015-01", "M"), "default_month": pd.Period("2015-02", "M"), "funded": 2000.0, "rate": 0.0, "term_months": 36, "net_loss": 1500.0})
    for i in range(28):
        rows.append({"id": 100+i, "grade": "A", "issue_month": pd.Period("2015-01", "M"), "default_month": pd.Period("2015-02", "M"), "funded": 0.0, "rate": 0.0, "term_months": 36, "net_loss": 0.0})

    # 29 B defaults
    for i in range(29):
        rows.append({"id": 200+i, "grade": "B", "issue_month": pd.Period("2015-01", "M"), "default_month": pd.Period("2015-02", "M"), "funded": 1000.0, "rate": 0.0, "term_months": 36, "net_loss": 200.0})

    df = pd.DataFrame(rows)
    lgds = lgd_by_grade(df, pd.Period("2015-12", "M"))

    assert abs(lgds["A"] - 0.666667) < 1e-5
    assert "B" not in lgds
    assert abs(lgds["pooled"] - ( (2000 + 29*200) / (3000 + 29*1000) )) < 1e-5

def test_panel_logic():
    import pandas as pd
    from ceclbench.panel import loan_month_panel
    from ceclbench.book import known_at

    rows = [{"id": 1, "issue_month": pd.Period("2015-01", "M"), "default_month": pd.Period("2015-05", "M"), "payoff_month": pd.NaT, "term_months": 36}]
    df = pd.DataFrame(rows)
    df["payoff_month"] = df["payoff_month"].astype("period[M]")
    df["default_month"] = df["default_month"].astype("period[M]")
    df["issue_month"] = df["issue_month"].astype("period[M]")
    df["addr_state"] = "CA"

    R = pd.Period("2015-12", "M")
    known = known_at(df, R)

    panel = loan_month_panel(known, R)
    assert len(panel) == 4
    assert list(panel["age"]) == [1, 2, 3, 4]
    assert list(panel["outcome"]) == ["stay", "stay", "stay", "default"]

    R_early = pd.Period("2015-03", "M")
    known_early = known_at(df, R_early)
    panel_early = loan_month_panel(known_early, R_early)
    assert len(panel_early) == 2
    assert list(panel_early["age"]) == [1, 2]
    assert list(panel_early["outcome"]) == ["stay", "stay"]


def test_path_after():
    import pandas as pd
    from ceclbench.macro import _load_macro, path_after
    _macro_df = _load_macro()
    original_macro = _macro_df.copy()

    try:
        # override _macro_df data just for CA
        _macro_df.loc[("CA", pd.Period("2015-12", "M")), "unemployment_rate"] = 6.0
        # Mean of last 120 ending at 2015-12 is 4.0
        # Actually, let's just use real test logic. We need a clean mock to ensure mean is exactly 4.0.
        # It's better to modify the in-memory dataframe.
        dates = pd.period_range("2006-01", "2015-12", freq="M")
        for d in dates:
            if d == pd.Period("2015-12", "M"):
                _macro_df.loc[("CA", d), "unemployment_rate"] = 6.0
            else:
                # We want the mean of the 120 months to be 4.0
                # Total sum needed = 4.0 * 120 = 480.
                # 2015-12 is 6.0, so the remaining 119 months should sum to 474.0
                # 474.0 / 119 = 3.983193277
                _macro_df.loc[("CA", d), "unemployment_rate"] = 474.0 / 119.0

        _macro_df.sort_index(inplace=True)

        R = pd.Period("2015-12", "M")
        path = path_after(R, "CA")

        # R+1 and R+12 are 6.0
        assert abs(path.loc[1] - 6.0) < 1e-9
        assert abs(path.loc[12] - 6.0) < 1e-9
        # R+18 is 5.0 (midpoint between 12 and 24)
        assert abs(path.loc[18] - 5.0) < 1e-9
        # R+24 and R+30 are 4.0
        assert abs(path.loc[24] - 4.0) < 1e-9
        assert abs(path.loc[30] - 4.0) < 1e-9

        # changing any rate after R leaves path_after unchanged.
        _macro_df.loc[("CA", pd.Period("2016-01", "M")), "unemployment_rate"] = 100.0
        path2 = path_after(R, "CA")
        assert (path == path2).all()
    finally:
        for col in _macro_df.columns:
            _macro_df[col] = original_macro[col]

def test_look_ahead_methods():
    import pandas as pd
    from ceclbench.data import load_loans
    from ceclbench.book import known_at
    from ceclbench.models import reserve
    from ceclbench.macro import _load_macro
    _macro_df = _load_macro()

    R = pd.Period("2015-12", "M")
    df1 = load_loans(FIXTURE_PATH).head(50)
    known1 = known_at(df1, R)

    # Save original reserves
    r1_scorecard = reserve(known1, R, "scorecard")["reserve"].sum()
    r1_macro = reserve(known1, R, "macro_hazard")["reserve"].sum()
    r1_gbm = reserve(known1, R, "gbm_hazard")["reserve"].sum()

    # Mutate outcomes after R
    df2 = df1.copy()
    mask = df2["default_month"].notna() & (df2["default_month"] > R)
    df2.loc[mask, "net_loss"] *= 10
    from ceclbench.data import OBS_END
    df2.loc[mask, "default_month"] = OBS_END

    known2 = known_at(df2, R)

    # Mutate unemployment rates after R
    mask_future = _macro_df.index.get_level_values("month") > R
    original_macro = _macro_df.copy()
    _macro_df.loc[mask_future, "unemployment_rate"] = 100.0

    try:
        r2_scorecard = reserve(known2, R, "scorecard")["reserve"].sum()
        r2_macro = reserve(known2, R, "macro_hazard")["reserve"].sum()
        r2_gbm = reserve(known2, R, "gbm_hazard")["reserve"].sum()

        assert abs(r1_scorecard - r2_scorecard) < 1e-9
        assert abs(r1_macro - r2_macro) < 1e-9
        assert abs(r1_gbm - r2_gbm) < 1e-9
    finally:
        # Restore macro
        for col in _macro_df.columns:
            _macro_df[col] = original_macro[col]

def test_controls_methods():
    import pandas as pd
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from ceclbench.panel import loan_month_panel
    from ceclbench.models import _prepare_features, SCORECARD_FEATURES
    from sklearn.linear_model import LogisticRegression

    rows = []
    np.random.seed(42)
    id_counter = 1

    for fico in np.linspace(600, 800, 2000):
        p = 0.5 * (800 - fico) / 200
        is_default = np.random.rand() < p
        rows.append({
            "id": id_counter,
            "issue_month": pd.Period("2015-01", "M"),
            "term_months": 36,
            "grade": "A",
            "rate": 0.1,
            "fico_range_low": fico,
            "annual_inc": 50000.0,
            "dti": 15.0,
            "funded": 1000.0,
            "default_month": pd.Period("2015-05", "M") if is_default else pd.NaT,
            "payoff_month": pd.NaT if is_default else pd.Period("2017-12", "M")
        })
        id_counter += 1

    df = pd.DataFrame(rows)
    df["annual_inc"] = 50000.0
    df["dti"] = 15.0

    R = pd.Period("2018-12", "M")
    panel = loan_month_panel(df, R)
    panel = _prepare_features(panel)

    # Check if log_inc is present, if not add it
    if "log_inc" not in panel.columns:
        panel["log_inc"] = np.log1p(panel.get("annual_inc", 0.0))
    if "dti" not in panel.columns:
        panel["dti"] = 15.0

    X = panel[SCORECARD_FEATURES]
    y = panel["outcome"].map({"stay": 0, "default": 1, "payoff": 2}).fillna(0).astype(int)

    model = LogisticRegression(solver="lbfgs", max_iter=2000)
    model.fit(X, y)

    probs = model.predict_proba(X)
    default_probs = probs[:, 1]

    auc = roc_auc_score(y == 1, default_probs)
    assert auc > 0.70

    y_shuffled = np.random.permutation(y)
    model.fit(X, y_shuffled)

    probs_shuffled = model.predict_proba(X)
    default_probs_shuffled = probs_shuffled[:, 1]

    auc_shuffled = roc_auc_score(y_shuffled == 1, default_probs_shuffled)
    assert 0.40 < auc_shuffled < 0.60


def test_prediction_features_match_training():
    # The model must see the same features for future months as it was trained on: log income once reached
    # prediction as 0, and the scorecard's monthly default chance came out near 0.7 against about 0.006 in training.
    import pandas as pd
    import ceclbench.models as m
    from ceclbench.data import load_loans
    from ceclbench.book import book_at
    from ceclbench.panel import loan_month_panel

    R = pd.Period("2013-12", "M")
    loans = load_loans(FIXTURE_PATH)
    book = book_at(loans[loans["term_months"] == 36], R)

    panel = loan_month_panel(book, R)
    m.fit_encoders(panel)
    panel = m._prepare_features(panel)
    model = m.BaseModel(m.SCORECARD_FEATURES, "lr")
    model.fit(panel)
    train_rate = panel.assign(d=panel["outcome"].eq("default")).groupby("age_bucket")["d"].mean()

    future = m._build_future_panel(book[book["state"] == "open"], R, None, None)
    future = m._prepare_features(future)
    predicted = model.predict_proba(future[m.SCORECARD_FEATURES])[:, 1].sum()
    expected = future["age_bucket"].map(train_rate).fillna(train_rate.mean()).sum()

    assert 0.5 < predicted / expected < 2.0


def test_method_summary_worked_example():
    import pandas as pd
    from ceclbench.backtest import method_summary
    # method a: reserves 90 and 130 against actual 100 and 100 -> |err| 10 + 30 = 40 of 200 = 0.2; net +20 of 200 = 0.1;
    # within 10%: only the first. method b: 100 against 100 -> 0, 0, 1.
    res = pd.DataFrame({
        "method": ["a", "a", "b"],
        "reserve": [90.0, 130.0, 100.0],
        "actual": [100.0, 100.0, 100.0],
    })
    s = method_summary(res).set_index("method")
    assert s.loc["a", "dates"] == 2
    assert abs(s.loc["a", "abs_error_share"] - 0.2) < 1e-12
    assert abs(s.loc["a", "net_error_share"] - 0.1) < 1e-12
    assert s.loc["a", "within_10pct"] == 1
    assert s.loc["b", "abs_error_share"] == 0.0
    assert s.loc["b", "within_10pct"] == 1
