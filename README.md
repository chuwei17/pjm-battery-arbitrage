# Battery arbitrage in the PJM day-ahead market

How much of the perfect-foresight profit can a commercial battery earn when it has to plan on a **price forecast**? This repository answers that for a 1 MW / 4 MWh battery in the PJM Dominion (DOM) zone, 2023 – Nov 2026. It compares simple baselines, ARIMA and singular spectrum analysis (SSA) on the same footing: plan the day on the forecast, then get paid at the actual day-ahead prices.

![Forecast comparison](figures/forecast_comparison.png)

## Main results

Common period 1 Jan 2024 – 23 Nov 2026 (1,058 days). Every forecast uses only prices published before the delivery day.

*Perfect foresight* is the profit the battery would earn if it knew the day's actual prices in advance: the most any forecast can achieve, and the denominator of the share below. The *hindsight* row (in italics) picks SSA's parameters using the delivery day's actual prices, which is not possible in practice; it is shown only to explain the result reported in the literature.

| Forecast | Share of perfect-foresight profit | RMSE ($/MWh) | Rank correlation | Losing days |
|---|---:|---:|---:|---:|
| SMA, 30 days | **89.9%** | 75.5 | 0.79 | 2 |
| Yesterday's prices | 89.9% | 52.6 | 0.79 | 1 |
| Same day last week | 82.8% | 95.9 | 0.71 | 7 |
| ARIMA, one order per year | 80.9% | 53.6 | 0.72 | 11 |
| ARIMA, one order per hour | 80.6% | 52.7 | 0.72 | 10 |
| SSA, layout A | 74.7% | 86.8 | 0.70 | 50 |
| SSA, layout B | 85.0% | 51.1 | 0.74 | 4 |
| *SSA B, (L, r) chosen with hindsight* | *97.2%* | *52.8* | *0.84* | *0* |

The ranking is stable from year to year ([results/share_of_pf_by_year.csv](results/share_of_pf_by_year.csv)): a 30-day moving average keeps between 88.8% and 90.6% of perfect-foresight profit in every year from 2023 to 2026.

**What we learned**

1. **Simple beats sophisticated here.** ARIMA and honestly tuned SSA earn significantly less than a 30-day moving average: they lose $17–52 per day relative to it, with 95% block-bootstrap intervals that exclude zero ([results/vs_sma30.csv](results/vs_sma30.csv)). Yesterday's prices do as well as the moving average, and the difference between the two is not significant.
2. **Low RMSE does not mean high profit.** The battery only needs to know *which hours* are cheap and dear, not the price level. The moving average has one of the worst RMSEs (75.5) but the best profit, because it ranks the hours as well as any other achievable method. SSA B has the lowest RMSE (51.1) and still earns less.
3. **The 97–98% reported for SSA needs hindsight.** Fiori Maccioni et al. (2025, *Energies* 18, 3309) report that SSA captures 97–98% of perfect-foresight profit (Sardinia zone of the Italian market). Choosing SSA's window length L and rank r **separately for each day, using that day's actual prices**, reproduces this level here (96–97%). When (L, r) are instead fixed in advance on the previous year's data, SSA falls to 75–85%, below the moving average.

## Method

**Dispatch (linear program).** For one day with hourly prices p_t:

```
maximize    Σ_t p_t (s_t − b_t)                    b = charge (buy), s = discharge (sell), MWh
subject to  e_t = e_{t−1} + b_t − s_t,   e_0 = 0     state of charge
            s_t ≤ e_{t−1}
            0 ≤ b_t, s_t ≤ 1 MW,   0 ≤ e_t ≤ 4 MWh
```

`battery/optimize.py` solves it with HiGHS (`scipy.optimize.linprog`). For speed, the evaluation plans with an equivalent dynamic program over integer states of charge. With integer capacity and no losses the LP has an integral optimum, so both give the same schedule value. The tests and `05_evaluate.py` check this on 200 random days and on all 1,788 actual days (largest difference 1e-12 $). Profit = Σ (s − b) × actual price − $2.88 per day (a cost of $0.03 per MWh of capacity per hour).

**Forecasts** (`scripts/04_forecasts.py`). All are day-ahead: forecast day D from prices up to D − 1.
- *Baselines*: 30-day moving average of each hour, yesterday's prices, same weekday last week.
- *ARIMA*: 24 daily series, one per hour. Orders are chosen once a year on the previous 365 days (KPSS for d, exhaustive p, q ≤ 7 by AICc). Coefficients are re-fitted every day on a 365-day window.
- *SSA*: layout A = 24 daily series, one step ahead; layout B = one hourly series, 24 steps ahead. (L, r) are searched over 24 ≤ L ≤ 65, 3 ≤ r ≤ 14 and chosen by RMSE on the previous calendar year.

**Evaluation** (`scripts/05_evaluate.py`). The metrics are:
- share of perfect-foresight profit;
- RMSE;
- Spearman rank correlation of the 24 hours;
- hit rates for the 4 cheapest and the 4 dearest hours;
- losing days;
- paired daily profit difference vs SMA30, with 95% moving-block bootstrap intervals (7-day blocks).

## Reproduce

The repository contains no price data (see [Data](#data)). Step 1 downloads it with your own PJM Data Miner 2 API key.

```bash
pip install -r requirements.txt
export PJM_API_KEY=...                # your own PJM Data Miner 2 key (PowerShell: setx PJM_API_KEY "...")
python scripts/01_download_prices.py  # a few minutes: non-members get 6 requests per minute
python scripts/02_build_prices.py
python scripts/03_arima_orders.py     # ~10–15 min on 8 cores
python scripts/04_forecasts.py        # ~30–40 min on 8 cores
python scripts/05_evaluate.py         # writes results/
python scripts/06_figures.py          # writes figures/
pytest tests
```

Data and intermediate files go to `./data` and `./outputs`, or to `$BATTERY_DATA_DIR` and `$BATTERY_OUT_DIR` if those are set. Both folders are git-ignored.

## Data

The data are hourly day-ahead LMPs for the DOM zone (pnode 34964545), feed `da_hrl_lmps`, from [PJM Data Miner 2](https://dataminer2.pjm.com/). PJM's terms of use do not allow redistributing these data or data derived from them without a PJM Redistribution License. **This repository therefore contains no prices or forecasts**, only code, aggregate profit statistics and figures. To rerun the analysis, download the data with your own key.

## Limitations

- No round-trip losses, and no limit on cycles per day.
- The battery is a price-taker in the day-ahead market only: no real-time or ancillary-service revenue, and no market impact.
- 2026 runs to 23 Nov. Results are for one zone and one battery size.

## Layout

```
battery/      optimize.py (LP + DP), ssa.py, arima.py, metrics.py, data.py, config.py
scripts/      01–06, run in order
tests/        LP = DP, LP constraints, SSA engine checks
results/      summary tables (published)
figures/      README figure
```

## License

MIT
