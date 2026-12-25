"""Make tests/fixtures/loans_synthetic.csv: 3,000 invented loans in the layout of the Lending Club file.

    python scripts/make_synthetic.py

No real loan is used. Each loan is drawn with a fixed seed from round, made-up assumptions (below) and lives month by
month until it defaults, is paid off early or reaches its term, so the file has the 21 columns ceclbench reads, in the
same text formats (" 36 months", "10.50%", "Dec-2014"). It is for tests and for trying the commands; results on it
say nothing about real lenders.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "loans_synthetic.csv"
N = 3000
FIRST, LAST, SNAPSHOT = pd.Period("2009-01", "M"), pd.Period("2019-12", "M"), pd.Period("2020-05", "M")
GRADES = "ABCDEFG"
GRADE_SHARE = [0.20, 0.30, 0.25, 0.13, 0.07, 0.03, 0.02]
GRADE_RATE = [0.07, 0.10, 0.14, 0.18, 0.22, 0.25, 0.28]          # yearly interest
GRADE_DEFAULT = [0.002, 0.004, 0.007, 0.010, 0.013, 0.016, 0.020]  # monthly chance of default
MONTHLY_PAYOFF = 0.015


def pick(rng, values, share=None):
    return str(rng.choice(values, p=share))


def month(p):
    return p.strftime("%b-%Y")


def loan(rng, number):
    span = (LAST - FIRST).n
    issue = FIRST + int(span * np.sqrt(rng.random()))             # more loans in later years
    g = int(rng.choice(7, p=GRADE_SHARE))
    term = 60 if rng.random() < 0.3 else 36
    rate = GRADE_RATE[g] + rng.integers(-3, 4) * 0.0025
    funded = float(rng.integers(2, 71) * 500)
    fico = float(rng.integers(132, 160) * 5)
    p_default = GRADE_DEFAULT[g] * np.exp((720 - fico) / 100)
    r = rate / 12
    payment = funded * r / (1 - (1 + r) ** -term)

    balance, last_paid, status = funded, None, "Current"
    for age in range(1, term + 1):
        now = issue + age
        if now > SNAPSHOT:
            break
        u = rng.random()
        if u < p_default:
            status = "Charged Off"
            break
        last_paid = now
        if u < p_default + MONTHLY_PAYOFF or age == term:
            balance, status = 0.0, "Fully Paid"
            break
        balance -= payment - balance * r
    lost = balance if status == "Charged Off" else 0.0
    recovered = round(lost * 0.10, 2) if rng.random() < 0.5 else 0.0
    if status != "Current" and issue < pd.Period("2010-01", "M") and rng.random() < 0.2:
        status = "Does not meet the credit policy. Status:" + status
    return {
        "id": number,
        "funded_amnt": funded,
        "term": f" {term} months",
        "int_rate": f"{rate:.2%}",
        "grade": GRADES[g],
        "sub_grade": f"{GRADES[g]}{rng.integers(1, 6)}",
        "emp_length": pick(rng, ["< 1 year", "1 year", "3 years", "5 years", "8 years", "10+ years"]),
        "home_ownership": pick(rng, ["MORTGAGE", "RENT", "OWN"], [0.5, 0.4, 0.1]),
        "annual_inc": float(round(np.exp(rng.normal(11.1, 0.5)), -3)),
        "verification_status": pick(rng, ["Not Verified", "Source Verified", "Verified"]),
        "issue_d": month(issue),
        "loan_status": status,
        "purpose": pick(rng, ["debt_consolidation", "credit_card", "home_improvement", "other"], [0.5, 0.25, 0.15, 0.1]),
        "addr_state": pick(rng, ["CA", "TX", "NY", "FL", "IL", "OH", "GA", "WA"]),
        "dti": round(float(rng.uniform(2, 35)), 2),
        "fico_range_low": fico,
        "revol_util": f"{rng.uniform(0, 95):.1f}%",
        "total_rec_prncp": round(funded - balance, 2),
        "recoveries": recovered,
        "collection_recovery_fee": round(recovered * 0.2, 2),
        "last_pymnt_d": month(last_paid) if last_paid is not None else "",
    }


def main():
    rng = np.random.default_rng(0)
    df = pd.DataFrame([loan(rng, i) for i in range(1, N + 1)])
    df.to_csv(OUT, index=False, lineterminator="\n")
    print(f"{len(df)} synthetic loans, {df.loan_status.str.contains('Charged Off').sum()} defaulted -> {OUT.name}")


if __name__ == "__main__":
    main()
