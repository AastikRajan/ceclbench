import numpy as np
import pandas as pd

def scheduled_balance(funded, rate, term_months, months_on_book):
    """
    Returns the level-payment loan balance after `months_on_book` payments.
    0 when months_on_book >= term_months.
    """
    # Keep track of scalars
    is_scalar = (np.isscalar(funded) and np.isscalar(rate) 
                 and np.isscalar(term_months) and np.isscalar(months_on_book))

    # Force arrays for vectorized operations
    funded = np.atleast_1d(np.asarray(funded, dtype=float))
    rate = np.atleast_1d(np.asarray(rate, dtype=float))
    term_months = np.atleast_1d(np.asarray(term_months, dtype=float))
    months_on_book = np.atleast_1d(np.asarray(months_on_book, dtype=float))

    r = rate / 12.0
    
    # Periodic payment
    # P = r * PV / (1 - (1 + r)**(-n))
    # where n is term_months
    
    # Handle r=0 case
    payment = np.zeros_like(funded)
    mask_r = r > 0
    
    if np.any(mask_r):
        payment[mask_r] = r[mask_r] * funded[mask_r] / (1 - (1 + r[mask_r]) ** (-term_months[mask_r]))
    
    mask_zero_r = ~mask_r
    if np.any(mask_zero_r):
        payment[mask_zero_r] = funded[mask_zero_r] / term_months[mask_zero_r]
        
    # Balance after m payments
    # Bal = PV * (1+r)**m - P * ((1+r)**m - 1) / r
    
    bal = np.zeros_like(funded)
    
    if np.any(mask_r):
        factor = (1 + r[mask_r]) ** months_on_book[mask_r]
        bal[mask_r] = funded[mask_r] * factor - payment[mask_r] * (factor - 1) / r[mask_r]
        
    if np.any(mask_zero_r):
        bal[mask_zero_r] = funded[mask_zero_r] - payment[mask_zero_r] * months_on_book[mask_zero_r]
        
    # Ensure balance doesn't go below 0 or beyond term
    bal = np.maximum(bal, 0.0)
    bal[months_on_book >= term_months] = 0.0
    
    # Return scalar if input was scalar
    if is_scalar:
        return float(bal[0])
    
    return bal


def known_at(loans, R):
    """
    Returns the loan table as it looked at the end of month R.
    - Loans issued after R removed.
    - Loans whose default_month or payoff_month is after R are shown as open:
      default_month, payoff_month, net_loss set to missing/0.
    """
    if isinstance(R, str):
        R = pd.Period(R, freq="M")
        
    df = loans.copy()
    
    # Remove loans issued after R
    df = df[df["issue_month"] <= R].copy()
    
    # Find loans where outcome is after R
    mask_default = df["default_month"].notna() & (df["default_month"] > R)
    mask_payoff = df["payoff_month"].notna() & (df["payoff_month"] > R)
    
    # Revert their state to 'open'
    mask_open = mask_default | mask_payoff
    
    if mask_open.any():
        df.loc[mask_open, "default_month"] = pd.NaT
        df.loc[mask_open, "payoff_month"] = pd.NaT
        df.loc[mask_open, "net_loss"] = 0.0
        
    return df


def book_at(loans, R):
    """
    For loans issued on or before R, returns state at R ("paid", "defaulted" or "open"),
    months_on_book (months from issue_month to R), and scheduled balance for open loans.
    """
    if isinstance(R, str):
        R = pd.Period(R, freq="M")
        
    df = known_at(loans, R)
    
    # Calculate months_on_book
    # For Period arrays, we can do (R - issue_month).apply(lambda x: x.n)
    df["months_on_book"] = (R - df["issue_month"]).apply(lambda x: x.n)
    
    # Determine state
    df["state"] = "open"
    df.loc[df["default_month"].notna() & (df["default_month"] <= R), "state"] = "defaulted"
    df.loc[df["payoff_month"].notna() & (df["payoff_month"] <= R), "state"] = "paid"
    
    # Calculate scheduled balance for open loans
    df["scheduled_balance"] = 0.0
    open_mask = df["state"] == "open"
    
    if open_mask.any():
        df.loc[open_mask, "scheduled_balance"] = scheduled_balance(
            df.loc[open_mask, "funded"].values,
            df.loc[open_mask, "rate"].values,
            df.loc[open_mask, "term_months"].values,
            df.loc[open_mask, "months_on_book"].values
        )
        
    return df
