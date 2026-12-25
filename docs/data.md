# Data facts (measured on the full file, 2026-10-12)

Source file: `Loan_status_2007-2020Q3.gzip` inside the Kaggle zip. Despite its name it is a plain CSV, 1.77 GB,
142 columns, 2,925,493 loans. Dates are month strings like `Dec-2011` (format `%b-%Y`).

- `issue_d`: 2007-06 to 2020-09.
- `term`: " 36 months" (2,060,077) or " 60 months" (865,415), with a leading space.
- `int_rate` and `revol_util` are strings with a `%` sign.
- `loan_status`: Fully Paid 1,497,783; Current 1,031,016; Charged Off 362,548; Late (31-120 days) 16,154;
  In Grace Period 10,028; Late (16-30 days) 2,719; Issued 2,062; Default 433; and 2,749 rows starting
  "Does not meet the credit policy. Status:" followed by Fully Paid or Charged Off (treat as those statuses).
- There is no charge-off date column. `last_pymnt_d` is the month of the last payment received; 3,289 Charged
  Off loans have it empty (they never paid).
- `total_pymnt` equals `total_rec_prncp + total_rec_int + total_rec_late_fee + recoveries` (median absolute
  difference 0, 99th percentile under $0.005).
- The snapshot is mixed: 947,106 of the Current loans last paid in May-2020 and next pay in Jun-2020; 36,085 last
  paid in Oct-2020. Treat outcomes as observed only up to 2020-05.
- 121,543 loans were in an ACTIVE hardship plan at the snapshot (118,804 of them Current); 120,733 of those plans started in Apr-2020 or May-2020, the first COVID months.
- Fully resolved books (outcomes complete before 2020-05):
  - 36-month loans issued 2014-01 to 2016-12: 769,238 loans, $9.8B funded; all but 59 are Fully Paid, Charged
    Off or Default.
  - 60-month loans issued 2010-01 to 2014-12: 128,349 loans, $2.54B funded; all but 10 resolved.
- Net loss on a Charged Off or Default loan: `funded_amnt - total_rec_prncp - (recoveries - collection_recovery_fee)`.
  Summed over all Charged Off loans: $3.673B on $44.92B funded in total.

## Unemployment (macro/state_unemployment.csv)
- FRED series `<ST>UR` for the 50 states and DC, and `UNRATE` for the US: monthly, seasonally adjusted, percent,
  2005-01 to 2026-09. Columns: month (YYYY-MM), state (2-letter or US), unemployment_rate.
- 2025-10 is missing for every series (not published); 2026-09 is present for the US only. Neither month is inside
  the loan data's window (outcomes end 2020-05).
