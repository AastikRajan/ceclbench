import argparse
import time
import numpy as np
import pandas as pd
from ceclbench.models import reserve

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loans", type=int, default=100000, help="Number of open loans to simulate")
    args = parser.parse_args()

    np.random.seed(42)

    n_train = 200_000
    train_rows = []

    print(f"Building synthetic training book of {n_train} loans...")

    # We just need a generic dataframe that `loan_month_panel` can process
    R = pd.Period("2018-05", "M")

    # Let's generate a quick synthetic book.
    # issue_month can be 2015-01 to 2017-12
    issue_months = pd.period_range("2015-01", "2017-12", freq="M")

    # Pre-generate arrays for speed
    train_issues = np.random.choice(issue_months, n_train)
    # Default rate 5%, payoff rate 40%
    r = np.random.rand(n_train)
    outcomes = np.where(r < 0.05, "default", np.where(r < 0.45, "payoff", "open"))
    term = 36

    # Random ages at event
    event_ages = np.random.randint(1, term, n_train)

    default_months = []
    payoff_months = []

    for i in range(n_train):
        if outcomes[i] == "default":
            default_months.append(train_issues[i] + event_ages[i])
            payoff_months.append(pd.NaT)
        elif outcomes[i] == "payoff":
            default_months.append(pd.NaT)
            payoff_months.append(train_issues[i] + event_ages[i])
        else:
            default_months.append(pd.NaT)
            payoff_months.append(pd.NaT)

    train_df = pd.DataFrame({
        "default_month": pd.Series(default_months, dtype="period[M]"),
        "payoff_month": pd.Series(payoff_months, dtype="period[M]"),
        "id": np.arange(1, n_train + 1),
        "issue_month": train_issues,


        "term_months": term,
        "grade": np.random.choice(["A", "B", "C", "D"], n_train),
        "rate": 0.1,
        "fico_range_low": 700,
        "annual_inc": 50000.0,
        "dti": 15.0,
        "funded": 1000.0,
        "net_loss": 500.0,
        "revol_util": 0.5,
        "emp_length": "10+ years",
        "home_ownership": "MORTGAGE",
        "purpose": "debt_consolidation",
        "verification_status": "Verified",
        "addr_state": "CA",
        "state": outcomes
    })

    print(f"Building synthetic open book of {args.loans} open loans at age 6...")
    # Open loans at age 6 means issue_month = R - 6
    issue_month_open = R - 6
    open_df = pd.DataFrame({
        "id": np.arange(n_train + 1, n_train + 1 + args.loans),
        "issue_month": [issue_month_open] * args.loans,
        "default_month": pd.Series([pd.NaT] * args.loans, dtype="period[M]"),
        "payoff_month": pd.Series([pd.NaT] * args.loans, dtype="period[M]"),
        "term_months": term,
        "grade": np.random.choice(["A", "B", "C", "D"], args.loans),
        "rate": 0.1,
        "fico_range_low": 700,
        "annual_inc": 50000.0,
        "dti": 15.0,
        "funded": 1000.0,
        "net_loss": 500.0,
        "revol_util": 0.5,
        "emp_length": "10+ years",
        "home_ownership": "MORTGAGE",
        "purpose": "debt_consolidation",
        "verification_status": "Verified",
        "addr_state": "CA",
        "state": ["open"] * args.loans
    })

    full_book = pd.concat([train_df, open_df], ignore_index=True)

    print("Testing scorecard speed...")
    t0 = time.time()
    reserve(full_book, R, "scorecard")
    print(f"Scorecard took {time.time() - t0:.2f} seconds")

    print("Testing gbm_hazard speed...")
    t0 = time.time()
    reserve(full_book, R, "gbm_hazard")
    print(f"gbm_hazard took {time.time() - t0:.2f} seconds")

if __name__ == "__main__":
    main()
