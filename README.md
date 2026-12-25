# ceclbench

How far off would a lender's loan-loss reserve have been, in dollars, under each method banks use to set it?

US banks must hold a reserve for the losses they expect over the life of their loans (the CECL accounting rule).
Smaller banks often set it with a vintage loss-rate method; larger banks model each loan's probability of
default, loss given default and exposure. This repo sets the reserve each way on dates in the past, using only
what was known on that date, and compares it with the losses that actually followed.

## Result

On Lending Club's book at 8 past dates, the simplest method came closest. Summed over all 8 dates, the vintage
loss-rate method missed the losses that followed by 9.2%; the loan-level hazard models missed by 11.6% to 16.5%.
Every method under-reserved in total.

| method | what it does | total miss (sum of \|reserve - actual\| / sum of actual) | net (reserve - actual) / actual | dates within 10% |
|---|---|---|---|---|
| vintage | loss-rate curves by term and grade from older vintages, applied to each open vintage | 9.2% | -6.9% | 4 of 8 |
| macro_hazard | monthly logistic model (default / pay off early / stay) on loan features, loan age and state unemployment | 11.6% | -10.6% | 4 of 8 |
| gbm_hazard | the same monthly model with LightGBM | 12.6% | -11.9% | 4 of 8 |
| scorecard | the monthly logistic model without unemployment | 16.5% | -13.5% | 4 of 8 |
| macro_hazard_foresight | diagnostic only: macro_hazard given the unemployment that actually followed | 16.4% | -15.5% | 2 of 8 |

- The dates: 2012-12 to 2016-12 for 36-month loans (5 dates), 2012-12 to 2014-12 for 60-month loans (3 dates).
  The largest book is 36-month loans at 2016-12: 563,633 open loans, $4.92B scheduled balance. At every date and
  for every method, the reserve was between 0.73 and 1.20 times the actual loss.
- Knowing the future unemployment rate made the macro model worse, not better. US unemployment fell from 6.7% at
  2013-12 to 4.7% at 2016-12, while the losses that followed on open 36-month books rose from 5.9% to 7.7% of
  the balance. In this book, losses moved with something other than unemployment.
- Each hazard model turns its monthly default and early-payoff chances into a lifetime loss: for each remaining
  month, the chance the loan is still open, times its default chance, times the loss given default (by grade,
  from defaults known on the date) times the scheduled balance.

Limits: one lender and one product (unsecured consumer loans). The 8 books overlap from date to date, so the
8 results are not independent, and there are no confidence intervals: the gap between 9.2% and 11.6% might not
hold for another lender. Every loan open on a date had reached its last scheduled payment by 2019-12, before the
data ends (May 2020), so no COVID-period loss is in it. The model settings are listed in the report; none was
tuned on these dates.

## Run

    pip install -e ".[dev]"
    python -m pytest -q        # under a minute, needs no download
    python -m ceclbench.backtest --data tests/fixtures/loans_synthetic.csv --out reports/synthetic --apply --diagnostic-foresight

The last command runs every method on 3,000 synthetic loans, to show that it works; its numbers mean nothing.
To get the results above, download the full file
(see Data) and run the line below. It took 22 minutes and 9.4 GB of memory on a laptop, and a second run gave
the same numbers.

    python -m ceclbench.backtest --data <loans file> --out reports/full --apply --diagnostic-foresight

The full report is `reports/full/backtest.md` (per method, term and date: open loans, balance, reserve, actual).
It holds totals only, no single loans.

## Data

Lending Club loans issued 2007-06 to 2020-09 (Kaggle dataset `ethon0426/lending-club-20072020q1`, 2,925,493
loans). Download it with `kaggle datasets download ethon0426/lending-club-20072020q1` and pass the CSV path, or a
parquet copy of it (faster; the numbers above came from one), to the commands; it is not committed. Actual loss
is the net loss on loans issued by the date that defaulted after it: funded amount minus principal repaid minus
recoveries net of collection fees. The files were published by Lending
Club; the Kaggle page names no standard licence, so no real loan is in this repo. The tests use
`tests/fixtures/loans_synthetic.csv`: 3,000 loans invented by `scripts/make_synthetic.py` with a fixed seed. State
unemployment is from the Bureau of Labor Statistics, through FRED. Facts about the data that the code relies on: `docs/data.md`.

## Licence

The code is under the MIT licence. The loan data keep the terms of their source.

Built with AI coding agents (Claude Code, Jules) under my direction.
