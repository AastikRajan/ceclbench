import numpy as np
import pandas as pd

def reserve(known, R, segment=("term_months", "grade"), min_exposure=1e6):
    """
    Computes the vintage loss-rate method reserve for loans known at R.
    - segment: columns to split the pool by.
    - min_exposure: minimum funded amount required to use segment-specific rates at a given age.
      If below, pool over the term only.
      
    Returns a dataframe with columns segment, vintage (issue_month), and reserve, 
    plus total extrapolated_ages.
    """
    if isinstance(R, str):
        R = pd.Period(R, freq="M")
        
    df = known.copy()
    
    if isinstance(segment, str):
        segment = [segment]
    else:
        segment = list(segment)
        
    df["age"] = -1
    default_mask = df["default_month"].notna()
    df.loc[default_mask, "age"] = (df.loc[default_mask, "default_month"] - df.loc[default_mask, "issue_month"]).apply(lambda x: x.n)
    
    df["vintage"] = df["issue_month"]
    
    terms = df["term_months"].unique()
    results = []
    
    for term in terms:
        term_df = df[df["term_months"] == term].copy()
        max_age = term
        # A default after the scheduled last payment (1,896 of 363,742 in the full data)
        # counts at the last age, so the loss is not left out of every rate.
        term_df.loc[term_df["age"] > max_age, "age"] = max_age
        
        # Calculate pool over term only as fallback
        term_rates = pd.Series(0.0, index=range(1, max_age + 1))
        
        last_rate = 0.0
        
        # Vintages in this term
        all_vintages = term_df["issue_month"].unique()
        vintage_funded = term_df.groupby("issue_month")["funded"].sum().to_dict()
        
        for a in range(1, max_age + 1):
            vintages_reached = [v for v in all_vintages if (v + a) <= R]
            
            if not vintages_reached:
                term_rates[a] = last_rate
            else:
                total_funded = sum(vintage_funded[v] for v in vintages_reached)
                if total_funded > 0:
                    loans_reached = term_df[term_df["issue_month"].isin(vintages_reached)]
                    losses_at_a = loans_reached[loans_reached["age"] == a]["net_loss"].sum()
                    term_rates[a] = losses_at_a / total_funded
                else:
                    term_rates[a] = 0.0
                last_rate = term_rates[a]
                
        # Process segments
        group_cols = [c for c in segment if c != "term_months"]
        
        if not group_cols:
            groups = [(None, term_df)]
        else:
            groups = term_df.groupby(group_cols)
            
        for g_name, g_df in groups:
            segment_rates = pd.Series(0.0, index=range(1, max_age + 1))
            extrapolated_ages = 0
            
            last_rate = 0.0
            seg_vintages = g_df["issue_month"].unique()
            seg_vintage_funded = g_df.groupby("issue_month")["funded"].sum().to_dict()
            
            for a in range(1, max_age + 1):
                # Vintages in THIS GROUP that reached age a
                vintages_reached = [v for v in seg_vintages if (v + a) <= R]
                
                if not vintages_reached:
                    segment_rates[a] = last_rate
                    extrapolated_ages += 1
                else:
                    total_funded = sum(seg_vintage_funded[v] for v in vintages_reached)
                    
                    if total_funded < min_exposure:
                        segment_rates[a] = term_rates[a]
                    else:
                        loans_reached = g_df[g_df["issue_month"].isin(vintages_reached)]
                        losses_at_a = loans_reached[loans_reached["age"] == a]["net_loss"].sum()
                        if total_funded > 0:
                            segment_rates[a] = losses_at_a / total_funded
                        else:
                            segment_rates[a] = 0.0
                            
                last_rate = segment_rates[a]
                
            for vintage in seg_vintages:
                m = (R - vintage).n
                if m >= max_age:
                    continue
                    
                v_funded = seg_vintage_funded[vintage]
                rate_sum = segment_rates.loc[m+1:max_age].sum()
                res = v_funded * rate_sum
                
                row = {
                    "term_months": term,
                    "vintage": vintage,
                    "reserve": res,
                    "extrapolated_ages": extrapolated_ages
                }
                if isinstance(g_name, tuple):
                    for i, col in enumerate(group_cols):
                        row[col] = g_name[i]
                elif g_name is not None:
                    row[group_cols[0]] = g_name
                    
                results.append(row)
                
    if not results:
        cols = segment + ["vintage", "reserve", "extrapolated_ages"]
        return pd.DataFrame(columns=cols)
        
    res_df = pd.DataFrame(results)
    
    for col in segment:
        if col not in res_df.columns:
            res_df[col] = None
            
    cols = segment + ["vintage", "reserve", "extrapolated_ages"]
    return res_df[cols]
