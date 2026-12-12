# Freight Rate Prediction

Predict `posted_rate` for 12,000 loads (Nov-Dec 2025) from 48,000 labeled loads (Jan-Oct 2025),
plus a fixed December chart for one lane. Full write-up: `reports/freight_rate_report.pdf`.

## Result (forward-in-time validation, mean of 3 folds, loads with valid labels)

| Model | MAE | Median abs. % error |
|---|---|---|
| Naive median $/mile (equipment x distance) | $102.6 | 4.00% |
| Ridge | $66.7 | 2.48% |
| GBM with market features inside the trees | $93.7 | 2.80% |
| **Final: linear(market index, time drift) + GBM** | **$49.8** | **1.47%** |

Cities never seen in training: MAE $37.5 vs $35.2 when seen.
(Full table: `reports/cv_results_summary.csv`.)

## Approach in one paragraph

Validation data is *after* the labeled period, so everything is validated by training on the past and
predicting the next two months (no random split). Data issues (negative/missing weight, missing market
index, ~1.4% corrupted labels) are cleaned in `freight_rate/cleaning.py`. The model predicts log($/mile):
a **linear** part for the daily market index and a time drift (these extrapolate into Nov-Dec; trees
memorise day-level values and overfit) plus a **gradient-boosting** part for distance, equipment, weight,
quote_signal and geography (`freight_rate/models.py`).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the four provided CSVs in `data/` (they are git-ignored):
`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.

```bash
python -m freight_rate.eda                 # exploratory numbers + figures (~30 s)
python -m freight_rate.evaluate            # validation experiments (~3 min); --part time|city
python -m freight_rate.predict             # trains on all labels, writes the two prediction files
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
pip install -r requirements-report.txt && python reports/build_report.py   # optional: rebuild the PDF
```

Outputs: `validation_predictions.csv` (`load_id,predicted_rate`), `december_predictions.csv`,
`scorer_results/candidate_december.png`.

## Layout

```
freight_rate/
  config.py      paths and constants (label-outlier thresholds)
  cleaning.py    feature cleaning + corrupted-label detection
  features.py    feature construction (GBM features vs linear features)
  models.py      ridge, GBM, and the LinearPlusGBM hybrid
  validation.py  forward-in-time folds and metrics
  evaluate.py    model comparison, ablations, city holdout
  predict.py     final fit + submission files + December chart inputs
  eda.py         reproduces every exploratory number/figure in the report
reports/         CV results, figures, report builder, PDF
score.py         provided scorer (unchanged)
```

## Assumptions and limitations

- December chart: `market_index` for each day comes from `validation.csv`; `quote_signal` (not provided
  for the chart) is held at the training median.
- The time drift is extrapolated ~2 months past the last label; December seasonality is unobserved.
- Distances are not "corrected": long distance/straight-line ratios occur on short lanes (70-mile floor)
  and the listed distance predicts rate better than a recomputed one.
