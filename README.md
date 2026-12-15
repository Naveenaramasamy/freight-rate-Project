# Freight Rate Prediction

Predict `posted_rate` for 12,000 loads (Nov-Dec 2025) from 48,000 labelled loads (Jan-Oct 2025), plus a fixed
31-day December forecast for one lane (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb).

**Model:** LightGBM predicting `log(rate per mile)`; final prediction is the average of an L1-loss model (all rows) and a
squared-error model (rows without extreme labels), 3 seeds each.
**Validation:** expanding-window, time-based folds (always train on the past, score on the next two months) + an
unseen-city hold-out. Random K-fold is deliberately not used (same-day loads share market state and would leak).

## Submission files (top level)

`validation_predictions.csv`, `Freight_Rate_Report.docx` (and `.pdf`), `candidate_december.png`, `LOOM_SCRIPT.md` (talking points for the video).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# data files go in ./data : train_test.csv, validation.csv,
#                           validation_predictions_template.csv, december_chart_inputs.csv

python src/validate.py        # ~1.5 min: model comparison + time-based validation + plots
python src/tune.py            # optional, ~2 min: small hyper-parameter check
python src/train_predict.py   # ~1.5 min: final fit, writes both prediction files

python score.py --predictions outputs/validation_predictions.csv \
                --december-predictions outputs/december_chart_predictions.csv
node report/build_report.js   # optional: rebuilds the Word report (needs the `docx` npm package)
```

`score.py` (provided, unchanged) validates both files and writes `scorer_results/candidate_december.png`.

## Outputs

| File | What it is |
|---|---|
| `outputs/validation_predictions.csv` | The 12,000 final predictions, exactly `load_id,predicted_rate` |
| `outputs/december_chart_predictions.csv` | `december_chart_inputs.csv` with `predicted_rate` filled in |
| `outputs/Freight_Rate_Report.docx` / `.pdf` | Report: validation approach, results, December chart |
| `outputs/experiments.csv`, `experiments_by_fold.csv` | Every model compared, per fold and averaged |
| `outputs/cv_metrics.json`, `tuning.csv` | Unseen-city result and tuning check |
| `outputs/validation_plots.png`, `feature_importance.png` | Diagnostics used in the report |

## Layout

```
src/features.py       cleaning + label-free feature engineering
src/models.py         model definitions, metrics, final hyper-parameters
src/validate.py       time-based validation + model comparison
src/tune.py           small hyper-parameter check
src/train_predict.py  final fit + both prediction files
report/build_report.js  builds the Word report
```

## Key decisions

- **Time-based validation.** Four 2-month folds (Mar-Apr ... Sep-Oct). Fold 4 (train Jan-Aug, score Sep-Oct) is the headline.
- **Data quality.** Negative weights (sign errors, |w| >= 5,000) -> absolute value + flag; missing weight kept as NaN + flag;
  missing `market_index` filled with the day's mean + flag. About 1.4% of labels are extreme (rate/mile > 4 or < 1.2) and
  not explainable by any feature, so robust losses are used and metrics are reported on all rows and on non-extreme rows.
- **Market signals.** Daily means of `market_index` / `quote_signal` are computed from feature columns of train + validation
  (never labels). No month feature is used, since training has no Nov/Dec.
- **December chart.** The chart input has no market columns, so the daily means from `validation.csv` (which covers all of
  December) are used. This assumption is stated in the report.
- **Known limitation.** Trees cannot extrapolate beyond the market range seen in training (this hurts fold 1). Every
  Nov-Dec day is inside the training range, so it does not affect the final predictions.
