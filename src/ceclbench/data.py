import pandas as pd

OBS_END = pd.Period("2020-05", "M")

def load_loans(path):
    # Load required columns
    cols = [
        "id", "issue_d", "term", "int_rate", "grade", "sub_grade",
        "funded_amnt", "loan_status", "last_pymnt_d", "total_rec_prncp",
        "recoveries", "collection_recovery_fee", "fico_range_low", "dti",
        "annual_inc", "addr_state", "purpose", "home_ownership",
        "emp_length", "verification_status", "revol_util"
    ]
    if str(path).endswith(".parquet"):
        df = pd.read_parquet(path, columns=cols)
    else:
        df = pd.read_csv(path, usecols=cols, low_memory=False)
    # The full file holds one section-header row ("Loans that do not meet the credit policy")
    # with no issue date or term: not a loan.
    df = df[df["issue_d"].notna() & df["term"].notna()].copy()
    df["id"] = df["id"].astype("int64")
    
    # Rename columns to match requirements
    df = df.rename(columns={
        "issue_d": "issue_month",
        "int_rate": "rate",
        "funded_amnt": "funded",
        "loan_status": "status",
        "last_pymnt_d": "last_pay_month"
    })
    
    # Parse term_months
    df["term_months"] = df["term"].str.extract(r'(\d+)').astype(int)
    
    # Parse rate
    df["rate"] = df["rate"].str.replace('%', '').astype(float) / 100.0
    
    # Parse revol_util
    if "revol_util" in df.columns:
        df["revol_util"] = df["revol_util"].str.replace('%', '').astype(float) / 100.0
    
    # Clean status prefix
    df["status"] = df["status"].str.replace(
        "Does not meet the credit policy. Status:", "", regex=False
    )
    
    # Parse dates to Period("M")
    df["issue_month"] = pd.to_datetime(df["issue_month"], format="%b-%Y").dt.to_period("M")
    df["last_pay_month"] = pd.to_datetime(df["last_pay_month"], format="%b-%Y").dt.to_period("M")
    
    # Initialize default_month and payoff_month with NaT of Period type
    df["default_month"] = pd.Series(pd.NaT, dtype="period[M]", index=df.index)
    df["payoff_month"] = pd.Series(pd.NaT, dtype="period[M]", index=df.index)
    
    # Default rules
    df["defaulted"] = df["status"].isin(["Charged Off", "Default"])
    
    # default_month = last_pay_month + 1 month, or issue_month + 1 month when last_pymnt_d is empty
    default_mask = df["defaulted"]
    
    # For defaulted loans
    has_last_pay = default_mask & df["last_pay_month"].notna()
    no_last_pay = default_mask & df["last_pay_month"].isna()
    
    df.loc[has_last_pay, "default_month"] = df.loc[has_last_pay, "last_pay_month"] + 1
    df.loc[no_last_pay, "default_month"] = df.loc[no_last_pay, "issue_month"] + 1
    
    # payoff_month = last_pay_month when status is Fully Paid
    paid_mask = df["status"] == "Fully Paid"
    df.loc[paid_mask, "payoff_month"] = df.loc[paid_mask, "last_pay_month"]
    
    # net_loss = funded - total_rec_prncp - (recoveries - collection_recovery_fee) for defaulted loans, else 0
    df["net_loss"] = 0.0
    df.loc[default_mask, "net_loss"] = (
        df.loc[default_mask, "funded"] 
        - df.loc[default_mask, "total_rec_prncp"] 
        - (df.loc[default_mask, "recoveries"] - df.loc[default_mask, "collection_recovery_fee"])
    )
    
    # Return selected columns
    out_cols = [
        "id", "issue_month", "term_months", "rate", "grade", "sub_grade",
        "funded", "status", "last_pay_month", "default_month", "payoff_month",
        "net_loss", "fico_range_low", "dti", "annual_inc", "addr_state",
        "purpose", "home_ownership", "emp_length", "verification_status",
        "revol_util"
    ]
    return df[out_cols]

