# Market regime detection on Indian data: an out-of-sample evaluation

The original pipeline in `deepregime/` was developed between May and September 2026 and moved to this repository. The out-of-sample evaluation in `regime_eval/` was built in November 2026. The protocol comparison, simulation study and robustness checks were added in December 2026.

This project asks one question: does a regime model improve an equity and cash
timing rule on Indian market data, once the evaluation uses only information
available at the time of each decision?

On the data and settings used here, the answer is no. A hidden Markov model
(HMM) and a hidden semi-Markov model both reduce drawdown relative to holding
the NIFTY 50 ETF, but neither beats a static mix or plain volatility targeting,
and no Sharpe ratio difference is distinguishable from zero.

## What the strategy is

An equity and cash timing rule with a constant gold holding.

- The equity weight is between 20% and 80%. It is the probability-weighted
  average of per-regime weights, evenly spaced from 80% in the calmest regime
  to 20% in the most volatile.
- Gold is a constant 20%. Only the equity and cash split responds to the regime.
- The rest is in cash, earning the Indian overnight call-money rate.

Two regime models drive the rule:

- **Plain HMM.** Gaussian emissions with diagonal covariances on four features:
  daily log return, 21-day realised volatility, log India VIX, and drawdown from
  the 252-day high.
- **Explicit-duration hidden semi-Markov model.** The same emissions, but each
  regime has its own duration distribution (shifted negative binomial, at most
  252 days), estimated jointly with the emissions. The plain HMM is the special
  case of geometric durations.

## Results (real data, out of sample)

- Data: `NIFTYBEES.NS` and `GOLDBEES.NS` from Yahoo Finance (adjusted close,
  with the corrections listed below); cash and risk-free rate from FRED series
  `IRSTCI01INM156N`.
- Out-of-sample window: 5 January 2015 to 30 October 2026, 2,918 trading days.
- Models are refitted every 63 trading days on an expanding window that ends the
  day before each block. The first training window is 19 January 2010 to
  31 December 2014.
- Figures are after costs of 10 basis points per unit of ETF turnover. Signals
  are computed at the close of day t and traded at the close of day t+1.

| Strategy | Annual return | Volatility | Sharpe ratio | Maximum drawdown | Turnover per year |
|---|---|---|---|---|---|
| Buy and hold `NIFTYBEES.NS` | 10.3% | 14.7% | 0.33 | −36.3% | 0.09 |
| Static mix 50/20/30 | 10.4% | 7.9% | 0.54 | −18.9% | 0.26 |
| 200-day moving average | 9.7% | 9.0% | 0.41 | −15.7% | 6.09 |
| Volatility targeting | 10.3% | 8.5% | 0.49 | −13.4% | 2.41 |
| Plain HMM strategy | 9.3% | 7.9% | 0.41 | −12.8% | 2.21 |
| Semi-Markov strategy | 9.2% | 7.9% | 0.41 | −12.1% | 2.13 |

Sharpe ratio difference, strategy minus benchmark, with a 95% interval from a
paired stationary block bootstrap (mean block 21 days, 10,000 resamples):

| Benchmark | Plain HMM strategy | Semi-Markov strategy |
|---|---|---|
| Buy and hold `NIFTYBEES.NS` | +0.08 (−0.27 to +0.42) | +0.07 (−0.28 to +0.41) |
| Static mix 50/20/30 | −0.13 (−0.37 to +0.13) | −0.13 (−0.38 to +0.13) |
| 200-day moving average | 0.00 (−0.25 to +0.25) | 0.00 (−0.26 to +0.26) |
| Volatility targeting | −0.08 (−0.21 to +0.04) | −0.09 (−0.21 to +0.03) |
| Plain HMM strategy | | −0.005 (−0.027 to +0.019) |

Every interval includes zero.

### What the evaluation showed

- **No improvement over simple rules.** Both regime strategies have a lower
  Sharpe ratio than the static mix and volatility targeting, and about the same
  as the moving-average rule.
- **Lower drawdown is the one visible effect.** The regime strategies have the
  smallest maximum drawdown in the table (about −12% to −13%, against −36% for
  buy and hold and −19% for the static mix). Volatility targeting gets most of
  that reduction without a regime model.
- **The semi-Markov change did not matter for allocation.** The two models'
  target weights have a correlation of 0.99, and the Sharpe difference between
  them is −0.005 (−0.027 to +0.019).
- **Costs.** The plain HMM strategy's Sharpe ratio is 0.44 before costs, 0.41 at
  10 basis points and 0.37 at 25. The semi-Markov strategy's is 0.43, 0.41 and
  0.36. The moving-average rule is the most cost-sensitive (0.48, 0.41, 0.31).
- **Sub-periods.** In 2015 to 2019 both regime strategies had a Sharpe ratio of
  0.09, below buy and hold (0.22). In 2020 they had about 0.99 against 0.50 for
  buy and hold, with a drawdown of −11% against −36%.
- **Number of states.** The in-window selection rule chose four states, the top
  of the allowed range, in 39 of 47 refits for the HMM and 40 of 47 for the
  semi-Markov model.

Tables for each cost level, the sub-periods and the per-refit diagnostics are in
`results/real/`.

### Regime durations (in-sample, descriptive)

`results/real/in_sample_survival_*.csv` hold Kaplan–Meier survival curves of
regime lengths for both models, fitted once on the full sample with three
states. These use the whole sample, including the evaluation window, and are
not trading results. The two models assign the same regime on 98% of days and
give nearly the same median regime lengths.

## How much look-ahead inflates the result (added afterwards)

`regime_eval/ladder.py` reruns the plain HMM strategy on the same data, window,
rule and 10 basis point costs under four protocols, with the number of states
fixed at 3 and at 4. It was added in December 2026, after the result above was
known. Its settings (`regime_eval/ladder_settings.toml`) were fixed and logged
before it was run, and it changes no result above.

| Protocol | Sharpe, 3 states | Sharpe, 4 states |
|---|---|---|
| P0: model fitted on the full sample, smoothed probabilities, same-day trading | 0.79 | 0.73 |
| P1: as P0, traded at the next close | 0.57 | 0.52 |
| P2: full-sample model, filtered probabilities | 0.49 | 0.48 |
| P3: walk-forward refits, filtered probabilities (causal) | 0.42 | 0.44 |
| P0 minus P3, with 95% interval | 0.37 (0.24 to 0.50) | 0.29 (0.17 to 0.41) |

P0 to P2 use the test period to fit the model, so they could not have been
traded. P0 would have beaten every benchmark. Most of the gap comes from
same-day trading. Tables: `results/real/ladder_*_main.csv`.

## Simulation study (synthetic data)

`regime_eval/simulation.py` runs the earlier pipeline's own data generator, where
the true regimes are known, over 30 random seeds. The regime calendar is the same
in every run. These figures describe that generator and are not evidence about
any market.

- **Number of states (the true number is 5).** The pipeline's information
  criterion chose 7, the largest allowed, in 26 of 30 runs. With its scaling
  corrected it still chose 7 in 19 of 30.
- **Look-ahead.** With four states, the leaky protocol (P0) had a mean Sharpe
  ratio of 1.37 and the causal one (P3) 0.97: a gap of 0.40 (95% interval 0.28 to
  0.52), after costs of 10 basis points per unit change in equity weight. Buy and
  hold had 0.89. Most of the gap comes from fitting on the full sample. Window:
  the last 1,060 days of each series.

Settings: `regime_eval/simulation_settings.toml`. Tables: `results/synthetic/sim_*.csv`.

## Robustness checks (added afterwards)

`regime_eval/checks.py`, with settings in `regime_eval/checks_settings.toml`. Real
data, same window and costs as the main result, except for the last item.

- **Duration cap.** With caps of 126 and 504 days instead of 252, the semi-Markov
  strategy's Sharpe ratio is 0.410 and 0.402, against 0.405.
- **Trading lag.** With a one-day lag, the P0 to P3 gap is 0.38 (3 states) and
  0.28 (4 states).
- **Bootstrap block length.** With mean blocks of 5, 10, 42 and 63 days, every
  interval in the Sharpe difference table still includes zero.
- **Bootstrap coverage (synthetic returns).** The 95% intervals contained the true
  difference in 93% to 95% of simulated cases. A true difference of 0.2 was
  detected in only 22% to 24%, so a moderate effect would usually be missed.

## How look-ahead is prevented

- **Filtered probabilities only.** `regime_eval/filter.py` computes the
  probability of each regime on day t from data up to day t. Library routines
  that use the whole sample are not used for signals.
- **Everything is fitted inside the training window:** the scaler, the model,
  the number of states (chosen on the last 20% of each window) and the ordering
  of states by volatility.
- **Trades are lagged.** A signal from the close of day t is traded at the close
  of day t+1 and first affects the return of day t+2.
- **Costs follow the trade.** The cost is 10 basis points times the traded value
  of the two ETFs, and is deducted from the capital that earns the next day's
  return. Moving cash is free.
- **A test checks all of this.** `tests/test_leakage.py` recomputes the signals
  with later data removed and requires earlier signals to be unchanged. It
  passes for both pipelines, and it fails, as it must, for a centred average,
  full-sample standardisation and the library's smoothed probabilities.

Where look-ahead could still enter:

- The features, the allowed numbers of states, the allocation weights and the
  cost level were chosen by the author with general knowledge of the period.
  They were fixed and committed before any out-of-sample result was computed
  (`regime_eval/settings.toml`), but they are not the output of a blind process.
- The data corrections for December 2019 sit inside the evaluation window. They
  follow a published split notice and are listed below.
- The earlier pipeline in `deepregime/` was run on the full sample before this
  evaluation was designed. No setting here was taken from its output.

## How many configurations were run

One for the main result. The settings were frozen before the out-of-sample period was examined, and
the evaluation was run once for each of the two models. It is reported at three
cost levels (0, 10 and 25 basis points), which were declared in advance. Nothing
was tuned afterwards. `results/config_log.csv` records every data check,
correction, pre-declared choice and run.

The protocol comparison, the simulation study and the robustness checks are
further configurations, added in December 2026 after the main result was known.
Each had its settings fixed and logged before it was run, and none replaces a
result above.

## Reproducing the results

Python 3.13.

```
pip install -r requirements-eval.txt
python -m regime_eval.data download
python reproduce.py
pytest tests -m "not slow"
```

`reproduce.py` rebuilds the panel, reads the committed walk-forward signals and
regenerates every table, including the protocol comparison, the simulation study
and the robustness checks. `python reproduce.py --refit` refits every model from
scratch, which takes over an hour. `pytest tests` without the marker also runs the
slow tests, including the two look-ahead tests on the real pipeline.

To see the results on one page, run this after `reproduce.py` and open
`results/dashboard.html` in a browser:

```
python -m regime_eval.dashboard
```

It only displays the saved results. The page contains daily returns, so it is not
in this repository.

**Market data is not in this repository.** `download` fetches it from Yahoo
Finance and FRED. Yahoo revises adjusted prices, so a later download may not
match the one used here. `data/processed/panel_meta.json` holds SHA-256
fingerprints of the files used; if yours differ, the numbers may differ too.

### Data corrections

Both are applied by `regime_eval/data.py` and logged in `results/config_log.csv`.

- `NIFTYBEES.NS`, 5 and 8 February 2010 and 6 and 7 October 2010: the Yahoo
  price jumps away from the NIFTY 50 index for one day and returns the next. The
  ETF's return is replaced by the index's return on those four days.
- Both ETFs, 19 and 20 December 2019: the Yahoo closes on the two ex-split days
  are one split ratio too low. They are multiplied by the published ratio (10
  for `NIFTYBEES`, 100 for `GOLDBEES`; NSE Clearing circular NCL/CMPT/42889).

India VIX is missing on 21 days; the previous value is carried forward. No gap
is longer than one trading day.

## Which outputs are real and which are synthetic

- Everything in `results/real/` comes from real market data.
- Everything in `results/synthetic/` comes from simulated series: the simulation
  study (`sim_*`) and the bootstrap coverage check. Each table says so in its
  first line.
- The tests also use simulated series, where the true answer has to be known.
- The earlier pipeline in `deepregime/` has a synthetic data generator with a
  hard-coded regime calendar, and falls back to it without warning if a download
  fails. Any output it prints with `--synthetic`, including its regime-duration
  table, describes that simulated series and says nothing about the market.

## Limitations

- **One path.** There is one out-of-sample history of about twelve years. The
  intervals are wide, and a different period could rank the strategies
  differently.
- **Low power.** Twelve years of daily data would usually miss a true Sharpe
  ratio difference of 0.2.
- **One crash.** The lower drawdown of the regime strategies comes from 2020.
- **Simulation.** It uses one generator with one fixed regime calendar, so its
  intervals reflect random noise only.
- **Cash rate.** Cash earns the overnight call-money rate, an interbank rate and
  not a Treasury bill yield. It is a monthly average, applied with a one-month lag.
- **Duration cap.** Regime lengths are capped at 252 trading days. In 7 of 47
  refits, more than 5% of a regime's expected endings fell at the cap (the
  highest share was 9%).
- **State count at the edge.** The selection rule usually picked the largest
  allowed number of states, so the range itself may be binding.
- **Fitting limits.** The semi-Markov fit stops after 30 iterations, which some
  fits reach before fully converging.
- **Costs.** A flat cost per unit of turnover stands in for brokerage, spread
  and impact. Taxes are ignored.
- **Data.** Prices come from Yahoo Finance and needed the corrections above.
  Other errors may remain.
- **Fixed weights.** The per-regime weights are set by rule, not optimised.

## Layout

| Path | Contents |
|---|---|
| `regime_eval/` | The evaluation: data cache, features, filter, both models, walk-forward loop, backtest, benchmarks, bootstrap, protocol comparison, simulation study, robustness checks |
| `regime_eval/settings.toml` | The frozen settings of the main result |
| `regime_eval/*_settings.toml` | Settings of the protocol comparison, simulation study and robustness checks |
| `tests/` | Known-answer tests and the look-ahead tests |
| `reproduce.py` | Regenerates every reported number |
| `results/real/` | Output tables and walk-forward signals (real data) |
| `results/synthetic/` | Output tables of the simulated series |
| `results/config_log.csv` | Log of every check, correction, choice and run |
| `deepregime/` | The earlier pipeline, kept unchanged at tag `v2-audited`. It is not used by the evaluation and has known defects, including look-ahead in its backtests. |
