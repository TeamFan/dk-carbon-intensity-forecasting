# Forecasting Danish grid carbon intensity for flexible data-centre load

[Read PDF](https://teamfan.github.io/dk-carbon-intensity-forecasting/danish-carbon-intensity.pdf) · [GitHub](report/main.pdf) · [LaTeX](report/main.tex) · [Results](results/)

A flexible computing job can move to another hour or to another site.
In western and eastern Denmark (DK1 and DK2), the scheduling decision
depends on the hourly ranking of carbon intensity. The choice of site
also depends on the expected saving relative to the cost of a transfer.

## When to run a job

At 16:00 UTC the operator schedules the next UTC day. The replay assumes
that prices and renewable forecasts arrive on the publication schedule
in Table 1. For hours beyond the cleared delivery date it uses inputs
from 24 hours earlier. The first half of 2023
initialises the models, the second sets the tuning parameters, and the
test period runs from January 2024 through September 2026.

| Day-ahead measure | DK1 | DK2 |
| --- | ---: | ---: |
| Carbon MAE, diurnal persistence → adaptive ARX (g CO₂/kWh) | 47.9 → 27.9 | 27.3 → 18.4 |
| Carbon MAE, boosted trees (g CO₂/kWh) | 29.7 | 17.9 |
| Pooled coverage of the 90% adaptive conformal interval | 90.0% | 90.5% |
| Reduction relative to uniform operation, 6 MWh/day scheduled with ARX | 24.4% | 22.6% |

![Scheduling value of day-ahead forecasts in the two zones](results/figures/scheduling_value.png)

## When to move a job

The [100-site simulation](results/dispatch.csv) compares identical jobs on
963 days with complete data in both zones. A rolling combination of ARX
and boosted trees supplies the forecasts. Each pair of sites can move up
to two jobs, with a fleet limit of 30 moves at 5 kg CO₂ each.

| Decisions available | Mean cost (kg CO₂/MWh) |
| --- | ---: |
| Choose start times a day ahead, keep jobs local | 70.77 |
| Also allow transfers a day ahead | 67.43 |
| Revise start times hourly at the assigned sites | 65.39 |
| Revise both timing and destination hourly | 64.46 |

Day-ahead transfers raise costs on 167 days. At an additional
[daily reservation charge](results/activation.csv) of 4 kg CO₂/MWh,
booking only when forecast savings exceed the charge saves 0.82 kg CO₂/MWh
over staying local. Booking every day costs an extra 0.67. The
[hourly comparison](results/intraday.csv) keeps the same jobs and transfer
allowance. All policies use average consumption intensity and hold the
historical grid trajectory fixed.

## Scope of the other calculations

The appendix considers [30 sites with different operating windows](src/flexibility.py)
and divisible work that stays local. A pooled schedule leaves 7.6–7.9%
of planned energy undeliverable. A network flow assigns all 95.647 MWh
and gives a minimum shared peak of 4.359 MW.

The [pre-auction calculation](src/market.py) predicts prices at 09:00 UTC
before the market clears. Its [daily losses](results/market.csv) cover
24,095 hours on 1,004 Copenhagen delivery dates. The scheduling study
uses published prices once available. The additional online selection
rules in the policy script are exploratory comparisons.

## Data

[Energinet, Energi Data Service](https://www.energidataservice.dk/) supplies
the observations. The [hourly archive](data/signals/) contains hourly
means of `CO2Emis` and `CO2EmisProg` and day-ahead wind and solar
forecasts from `Forecasts_Hour` ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The target requires nine of twelve five-minute readings. The archived
prognosis includes intraday updates and serves as a screening series and
reference. The [input construction](src/features.py) applies the release
times in Table 1 of the report.

The [forecast scores](results/forecast_summary.json) report coverage,
mean width and the number of empty prediction sets for each calibrated
interval. If the adjusted endpoints cross, the set has zero width and
counts as a miss. The [day-ahead forecasts](results/forecasts/) retain
the individual endpoints. The hourly forecast files stay local.

Energinet's [terms](https://www.energidataservice.dk/terms-and-conditions)
exclude `Elspotprices` and `DayAheadPrices` from the general licence.
The download script retrieves the two price series for DK1, DK2, DE,
NO2, SE3 and SE4 locally. It averages quarter-hourly prices from 1 October
2025 onwards. The [API](https://www.energidataservice.dk/guides/api-guides)
uses Copenhagen time for request dates. The end date of 1 October 2026
leaves the last two hours of 30 September UTC empty.

## Reproduction

From the repository root, the two commands below replay the archived
day-ahead forecasts with NumPy and pandas. They write the daily policy
and fleet results without downloading market data.

```bash
python src/policy.py
python src/flexibility.py
```

To fit the models and reproduce the full study, run the following in a
Python environment with the dependencies in [requirements.txt](requirements.txt).
The rolling forecasts take about 90 minutes on two CPU cores.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/data.py --prices-only
python src/run_forecast.py
python src/evaluate.py
python src/run_schedule.py
python src/market.py
python src/flexibility.py
python src/make_numbers.py
python src/policy.py
python src/intraday.py
```

`python src/data.py` fetches the carbon and renewable inputs as well.
Add `--curl` to use the system HTTPS client or `--skip-download` to use
the existing raw cache. Both `data/raw/` and `data/processed/` stay local.

With the local hourly tables in place, `python src/intraday.py` needs
only NumPy, pandas and the archived day-ahead results. It reconstructs
the 12 short-term autoregressions for each zone and reports the paired
comparisons.

The report builds directly from the archived tables and figures with
`latexmk -cd -pdf report/main.tex`. The two forecast examples are available
for [DK1](results/figures/fan_DK1.pdf) and [DK2](results/figures/fan_DK2.pdf).
