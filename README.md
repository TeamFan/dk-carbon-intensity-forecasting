# Forecasting Danish grid carbon intensity for flexible data-centre load

[Read PDF](https://teamfan.github.io/dk-carbon-intensity-forecasting/danish-carbon-intensity.pdf) · [GitHub](report/main.pdf) · [LaTeX](report/main.tex) · [Results](results/)

A flexible computing job can move to another hour or to another site.
In western and eastern Denmark (DK1 and DK2), the scheduling decision
depends on the hourly ranking of carbon intensity. The choice of site
also depends on the expected saving relative to the cost of a transfer.

## Forecasts before and after the electricity auction

The first half of 2023 initialises the models. The second half sets the
tuning parameters. The test period runs from January 2024 through September
2026. The auction study follows Copenhagen delivery dates. The placement
study requires complete 24-hour UTC days in both zones.

| Test measure | DK1 | DK2 |
| --- | ---: | ---: |
| Pre-auction price MAE, previous day → rolling ridge (€/MWh) | 29.64 → 25.78 | 31.53 → 27.10 |
| Day-ahead carbon MAE, previous day → adaptive ARX (g CO₂/kWh) | 47.9 → 27.9 | 27.3 → 18.4 |
| Day-ahead carbon MAE, boosted trees (g CO₂/kWh) | 29.7 | 17.9 |
| Coverage of the 90% adaptive conformal interval | 90.0% | 90.5% |
| Reduction relative to uniform operation, 6 MWh/day scheduled with ARX | 24.4% | 22.6% |

At 09:00 UTC the rolling forecast estimates the probability of a zonal
price difference of at least €0.50/MWh. Across 24,095 delivery hours on
1,004 local dates, the Brier score falls from 0.2243 for the trailing
28-day frequency to 0.2145. [Daily market losses](results/market.csv)
include the number of hours on each date.

For a synthetic fleet of 30 sites (seed 7), adding up site limits produces
schedules that leave 7.6–7.9% of the planned energy undeliverable. A
[network flow](src/flexibility.py) respects each site's operating window,
places all 95.647 MWh and certifies a minimum shared peak of 4.359 MW.

![Scheduling value of day-ahead forecasts in the two zones](results/figures/scheduling_value.png)

On 963 matched days, a rolling combination of ARX and trees gives a mean
absolute error of 22.11 g CO₂/kWh across zones. Hourly intervals for the
difference between zones cover all 24 hours on 38.94% of days. Calibrating
against the daily maximum error widens the intervals and raises joint
coverage to 91.59%.

In the [100-site simulation](results/dispatch.csv) (seed 42), each pair
can move two jobs, with a fleet limit of 30 and a charge of 5 kg CO₂ per
move. With the same forecasts, mean cost falls from 70.77 kg CO₂/MWh for
local execution to 67.43 with transfers. Transfers cost more on 167 days.
At a [daily reservation charge](results/activation.csv) of 4 kg CO₂/MWh,
booking only when forecast savings exceed the charge saves 0.82 kg CO₂/MWh.
Booking every day costs an extra 0.67 kg CO₂/MWh. These comparisons use
average consumption intensity and hold the observed grid path fixed.

[Hourly dispatch](src/intraday.py) uses the latest short-term forecasts
to decide which jobs to start. On the [same 963 days](results/intraday.csv),
keeping the day-ahead assignments and updating only the start times costs
65.39 kg CO₂/MWh. Allowing the remaining jobs to change sites costs 64.46,
compared with 67.43 for the day-ahead schedule. A one-hour delay in the
forecast feed raises the hourly policy's cost to 65.50 kg CO₂/MWh.
The replay uses synthetic workloads and a fixed historical grid trajectory.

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
the 12 short-term autoregressions for each zone, reports the paired
comparisons and times the dispatch step at three fleet sizes.

The report builds directly from the archived tables and figures with
`latexmk -cd -pdf report/main.tex`. The two forecast examples are available
for [DK1](results/figures/fan_DK1.pdf) and [DK2](results/figures/fan_DK2.pdf).
