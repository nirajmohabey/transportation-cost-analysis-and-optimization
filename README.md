# Transportation cost analysis and optimization

Compare carrier quotes for the same route and service, then check how often each carrier arrived on time. The example uses synthetic data. The dashboard and command-line reports read the same three CSVs.

## Run locally

Use Python 3.12 in a virtual environment. From the project root, run `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```shell
python -m pip install -r requirements.txt
python main.py --basic
python main.py --ml
python main.py --dashboard
```

- `--basic` writes `analysis_report.txt` and `executive_insights_report.txt` to `output/reports/` plus PNGs in `output/visualizations/`. The bundled data produces 13 charts. The count changes with trip history and price differences. Use a fresh output folder to avoid mixing files from different runs.
- `--ml` compares the prediction methods described below. Running `python main.py` or using `--all` runs both batch analyses.
- `--dashboard` and `--frontend` start the same Streamlit app. Open the local URL printed in your terminal. The sidebar contains the filters, report download and separate CSVs for quotes and trips. On a phone, use the arrow in the upper left. Stop the server with Ctrl+C.

## Read the results

| Measure | Bundled example | How to check it |
| --- | ---: | --- |
| Quoted routes | 40 | Count distinct route IDs among the quotes. Each route has a direction and mode. |
| Quotes | 1,200 | Each route has 10 carriers and 3 service levels. |
| Mean quote | $246.66 | Average the individual prices, each calculated as distance in km times the quoted rate. |
| Recorded trips | 40 | Count each row of `trips.csv` once, including repeat trips on a route. |
| Mean signed delay | −3.60 min | Average the 40 delays. A negative number means early arrival. |
| On time or early | 25 of 40 (62.5%) | Count delays less than or equal to zero. |
| Company 1 | +44.50 min | Its two trips arrived 58 and 31 minutes late. |

Compare prices **within a route ID and service level**. The price difference is the highest quote minus the lowest, with the percentage measured against the highest. All carriers in the bundled example charge the same rate for a given service. Switching service levels changes the product. The data supports no claim of realized savings or actual spending.

Select **Company Performance** and **Company 1**. The dashboard should show 120 quotes and two trips. Select **Business Class** to narrow the quotes to 40. The trips still average +44.50 minutes because no purchased service level was recorded. Select **Air** to see 20 quotes and one trip with a delay of 31 minutes. Use **Reset filters** to return to all records.

## Input contract

| File | One row represents | Required fields |
| --- | --- | --- |
| `data/routes.csv` | One distinct route | Route ID, Origin, Destination, Mode of Transportation, Distance btw |
| `data/services.csv` | One quote per route, company and service | Route ID, Company ID, Company Name, Service Level, Cost per km ($) |
| `data/trips.csv` | One observed trip | Route ID, Company ID, Depart DateTime, Reach DateTime, Estimated Time, Delays |

Use UTF-8 CSVs, positive integer IDs and positive distances and rates. Quotes round to cents with half cents rounded up. A company ID must have one consistent name. Timestamps use `YYYY-MM-DD HH:MM:SS` on a common clock. Elapsed minutes must equal estimated minutes plus signed delay. A trips file with only the header represents no history.

The analyzer checks each quote against the route catalog and each trip against distinct route and carrier pairs. It keeps quotes in `analysis_df` and trips in `trip_df`. A service filter affects prices only. Company and mode filters affect both tables. Missing trip statistics remain unavailable. Blank fields, invalid keys, inconsistent timestamps and duplicate quote keys stop the load.

To generate a separate repeatable example, run `python src/data_generation.py --seed 42`. This writes to `output/sample_data/`. The generator creates a new example and leaves the original CSVs alone.

```python
from src.analyzer import TransportationCostOptimizer
from src.advanced_visualizer import AdvancedVisualizer

analysis = TransportationCostOptimizer()  # or pass "output/sample_data"
if not analysis.load_data():
    raise ValueError(analysis.error)
print(analysis.get_company_performance_analysis())
files = AdvancedVisualizer().generate_all_advanced_visualizations(
    analysis.analysis_df, analysis.trip_df
)
```

The optional exports include six HTML views, two PNGs and a network metrics CSV. Maps use approximate country coordinates and require a coordinate entry for each country. Some map assets require internet access when viewed.

## What the model can estimate

With a known rate, multiply the distance by the rate. The prediction example estimates a quote **before** the rate is known. Training and prediction use only origin, destination, service level, mode and distance. Carrier statistics, prices and trip outcomes never enter the input features.

The split holds both directions, all modes and every carrier for each country pair together. The example has only 10 independent pairs. Eight pairs (960 quotes) go to training and two pairs (240 quotes) to testing. Grouped cross-validation on the training set chooses the lowest mean absolute error (MAE). Each fold learns its own rates or category encoding. The final evaluation uses the untouched pairs.

| Method | Held-out MAE | Held-out RMSE |
| --- | ---: | ---: |
| Training mean | $146.34 | $172.80 |
| Random forest | $20.95 | $23.77 |
| Mean training rate per service × distance | $0.00 | $0.00 |

These results come from the bundled files with scikit-learn 1.10.0. The rate model recovers the simulator's fixed rates of $0.05, $0.10 and $0.15 per km. Its exact match gives no evidence of accuracy on market quotes. Use at least three distinct country pairs and include every evaluated mode and service in training. Unseen cities or countries are allowed. Unknown modes or service levels at prediction time raise a validation error.

`AdvancedCostPredictor.save_models()` and `load_trained_models()` persist and restore the fitted pipelines. Only load trusted local joblib artifacts. The optional statistical helpers summarize the quote catalog descriptively. A daily forecast needs at least 60 consecutive days of varying observations. The supplied quotes have no such history.

## Optional helpers

The dashboard is a local data explorer. It has no sign-in screen or REST server. The standalone `src.auth` module requires a fresh 32-byte key encoded as 64 hexadecimal characters in `SECRET_KEY`. Keep keys and local account files out of source control. Sessions live in one process and only the latest sign-in for a user remains active. Python functions decorated with `require_role` expect a trusted `security_manager` and a `token` as keyword arguments.

`RealTimeMonitor` requires a caller-supplied data source. The sample app starts no background monitor. External notifications are disabled by default and there is no email transport.

## Verify

```shell
python -m pip install -r requirements-dev.txt
python -m pip check
python -m ruff check --isolated --select E9,F .
python -m pytest -q -W error
```

The tests reconcile every carrier with the source trips, compare all 132 combinations of filters against raw CSV rows, exercise Streamlit startup and error recovery, check model leakage and reloads, and inspect generated chart and report data. The GitHub Actions workflow runs the checks on Python 3.12.
