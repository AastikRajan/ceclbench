import argparse
import sys
import os
import pandas as pd
from ceclbench.data import load_loans
from ceclbench.book import book_at
from ceclbench.vintage import reserve as vintage_reserve
from ceclbench.models import reserve as model_reserve

DATES = {36: ["2012-12", "2013-12", "2014-12", "2015-12", "2016-12"],
         60: ["2012-12", "2013-12", "2014-12"]}


def method_summary(res_df):
    """
    One row per method over all terms and dates: total |reserve - actual| as a share of total actual losses,
    total (signed) error as a share of total actual, and how many dates came within 10% of actual.
    """
    rows = []
    for method, g in res_df.groupby("method", sort=False):
        actual = g["actual"].sum()
        rows.append({
            "method": method,
            "dates": len(g),
            "abs_error_share": (g["reserve"] - g["actual"]).abs().sum() / actual,
            "net_error_share": (g["reserve"] - g["actual"]).sum() / actual,
            "within_10pct": int(((g["reserve"] / g["actual"] - 1).abs() <= 0.10).sum()),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Backtest reserve methods")
    parser.add_argument("--data", required=True, help="Path to loans CSV or parquet")
    parser.add_argument("--out", help="Directory to save reports")
    parser.add_argument("--apply", action="store_true", help="Write reports to disk")
    parser.add_argument("--allow-incomplete", action="store_true", help="Allow incomplete term observation")
    parser.add_argument("--dates", help="Override reserve dates, e.g. 36:2017-12,60:2014-12")
    parser.add_argument("--methods", default="vintage,scorecard,macro_hazard,gbm_hazard", help="Comma-separated methods to run")
    parser.add_argument("--diagnostic-foresight", action="store_true", help="Add macro_hazard_foresight as a diagnostic method")

    args = parser.parse_args(argv)
    dates_by_term = DATES
    if args.dates:
        dates_by_term = {}
        for item in args.dates.split(","):
            term, date = item.split(":")
            dates_by_term.setdefault(int(term), []).append(date)
    
    print(f"Loading data from {args.data}...")
    loans = load_loans(args.data)
    
    results = []
    total_negative_loss_loans = 0
    
    # Track used IDs for data saving
    used_ids = set()
    
    for term, dates in dates_by_term.items():
        for date_str in dates:
            R = pd.Period(date_str, "M")
            
            # Check if term + R <= 2019-12 (which is observed up to 2020-05)
            # 2019-12 because rule: every loan open on those dates matured by 2019-12.
            # "Refuse any term and date where R + term > 2019-12 unless --allow-incomplete."
            if not args.allow_incomplete:
                if R + term > pd.Period("2019-12", "M"):
                    print(f"Refusing term {term} at {date_str} (matures {R+term} > 2019-12). Use --allow-incomplete.", file=sys.stderr)
                    sys.exit(1)
            
            print(f"Evaluating term {term} at {R}...")
            
            # Subset data for this term
            term_loans = loans[loans["term_months"] == term].copy()
            if term_loans.empty:
                continue
                
            # Get book at R
            book = book_at(term_loans, R)
            
            # Find open loans
            open_mask = book["state"] == "open"
            open_loans = book[open_mask]
            
            num_open = len(open_loans)
            open_bal = open_loans["scheduled_balance"].sum() if num_open > 0 else 0.0
            
            if num_open == 0:
                continue
                
            methods = args.methods.split(",")
            if args.diagnostic_foresight:
                methods.append("macro_hazard_foresight")

            # Calculate actual loss
            # Actual = sum of net_loss of loans issued on or before R that defaulted after R
            # The book at R doesn't have the original outcomes for those that defaulted AFTER R (it set them to open).
            # So we go back to the original loans dataframe.
            
            # Loans issued on or before R
            issued_by_R = term_loans[term_loans["issue_month"] <= R]
            
            # Track these IDs for data saving
            used_ids.update(issued_by_R["id"].values)
            
            # Defaulted AFTER R
            defaulted_after_R = issued_by_R[
                issued_by_R["default_month"].notna() & 
                (issued_by_R["default_month"] > R)
            ]
            
            actual = defaulted_after_R["net_loss"].sum()
            
            # Track negative net_loss for reporting
            # "how many loans had a negative net_loss"
            # We count this among the loans used in the backtest (issued by R)
            # We will compute negative loss loans globally at the end using used_ids
            
            for method in methods:
                if method == "vintage":
                    res_df = vintage_reserve(book, R, segment=["term_months", "grade"], min_exposure=1e6)
                else:
                    # model_reserve uses perfect_foresight if the method is macro_hazard_foresight
                    res_df = model_reserve(book, R, method)

                total_reserve = res_df["reserve"].sum() if not res_df.empty else 0.0
                total_extrapolated = res_df.drop_duplicates(subset=["term_months", "grade"])["extrapolated_ages"].sum() if not res_df.empty else 0

                error = total_reserve - actual
                error_per_1B = error / (open_bal / 1e9) if open_bal > 0 else 0.0
                res_div_actual = total_reserve / actual if actual > 0 else float('inf')

                results.append({
                    "method": method + (" (DIAGNOSTIC)" if method == "macro_hazard_foresight" else ""),
                    "term": term,
                    "date": date_str,
                    "open_loans": num_open,
                    "open_balance": open_bal,
                    "reserve": total_reserve,
                    "actual": actual,
                    "error": error,
                    "error_per_1B": error_per_1B,
                    "reserve_div_actual": res_div_actual,
                    "extrapolated_ages": total_extrapolated
                })
            
    res_df = pd.DataFrame(results)
    
    # Print table
    if not res_df.empty:
        # Format for printing
        print_df = res_df.copy()
        print_df = print_df.drop(columns=["extrapolated_ages"])
        pd.options.display.float_format = '{:,.2f}'.format
        print("\nBacktest Results:")
        print(print_df.to_string(index=False))
        
    if args.apply and args.out:
        os.makedirs(args.out, exist_ok=True)
        
        # Write CSV
        csv_path = os.path.join(args.out, "backtest.csv")
        res_df.to_csv(csv_path, index=False)
        print(f"\nWrote {csv_path}")
        
        # Write MD
        md_path = os.path.join(args.out, "backtest.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Backtest report\n\n")
            f.write(f"Data: {os.path.basename(args.data)}\n\n")
            if not res_df.empty:
                # Manually create markdown table to avoid tabulate dependency
                headers = res_df.columns.tolist()
                f.write("| " + " | ".join(headers) + " |\n")
                f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
                
                # Write rows
                for _, row in res_df.iterrows():
                    formatted_row = []
                    for col in headers:
                        val = row[col]
                        if isinstance(val, float):
                            formatted_row.append(f"{val:.2f}")
                        else:
                            formatted_row.append(str(val))
                    f.write("| " + " | ".join(formatted_row) + " |\n")
            else:
                f.write("No results.")

            if not res_df.empty:
                f.write("\n\n## By method, all dates\n")
                f.write("abs_error_share: sum of |reserve - actual| over sum of actual; net_error_share: sum of "
                        "(reserve - actual) over sum of actual; within_10pct: dates whose reserve was within 10% of actual.\n\n")
                f.write("| method | dates | abs_error_share | net_error_share | within_10pct |\n|---|---|---|---|---|\n")
                for _, r in method_summary(res_df).iterrows():
                    f.write(f"| {r['method']} | {r['dates']} | {r['abs_error_share']:.3f} | {r['net_error_share']:+.3f} | {r['within_10pct']} |\n")

            f.write("\n\n## Method Settings\n")
            f.write("- **vintage**: segment=['term_months', 'grade'], min_exposure=1e6\n")
            f.write("- **scorecard**: Multinomial LogisticRegression(solver='lbfgs', max_iter=2000)\n")
            f.write("- **macro_hazard**: Multinomial LogisticRegression(solver='lbfgs', max_iter=2000) with state unemployment\n")
            f.write("- **gbm_hazard**: LightGBM (objective: multiclass, num_class: 3, num_leaves: 31, learning_rate: 0.05, min_data_in_leaf: 200, seed: 0, 300 rounds)\n")
            if args.diagnostic_foresight:
                f.write("- **macro_hazard_foresight**: macro_hazard using perfect foresight for unemployment path\n")

            f.write(f"\n\nData rows used: {len(used_ids)}\n")
            used_loans = loans[loans["id"].isin(used_ids)]
            total_neg_loss = (used_loans["net_loss"] < 0).sum()
            f.write(f"Loans with negative net_loss: {total_neg_loss}\n")
        print(f"Wrote {md_path}")

if __name__ == "__main__":
    main()
