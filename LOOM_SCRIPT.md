# Loom script (2-3 minutes, camera on)

Speak in your own words; this is a guide. Have the report and `src/features.py` open.

**0:00 - Intro (10s)**
"Hi, I'm Naveena. I'll walk through my freight rate prediction: what I found in the data, how I validated, the model, and the code."

**0:10 - Key findings from exploring the data (35s)**
- Train is Jan-Oct, validation is Nov-Dec, so the real task is forecasting the *next two months*.
- Rate per mile falls with distance (about $2.80 on short hauls to under $1.90 beyond 2,500 miles), rises a bit with weight, and Reefer > Flatbed > Dry Van.
- The daily market level (`market_index`) drives day-to-day swings, with a weekly cycle.

**0:45 - Data-quality issues and fixes (35s)** (show the table in section 2 of the report)
- 292 negative weights: always |w| >= 5,000, so sign errors -> absolute value + flag.
- Missing weight (300) and market_index (374): NaN/day-mean fill plus flags.
- About 1.4% of labels are extreme (rate/mile above 4 or below 1.2) and not predictable -> robust losses.
- 8 cities appear only in validation -> I use coordinates instead of city IDs, and tested this with an unseen-city hold-out.

**1:20 - Training and validation approach (30s)** (show the fold table, section 3)
- Time-based expanding windows, not random K-fold, because loads on the same day share market state and a random split would leak it.
- Four folds, each training on the past and scoring the next two months. Headline: train Jan-Aug, test Sep-Oct, median error 1.9%, MAE about $106 versus $229 for the baseline.
- Be honest: fold 1 was weak because trees cannot extrapolate past the market range they saw. Nov-Dec is inside the training range, so it does not affect the final run.

**1:50 - Why this model (25s)** (show the experiment table, section 4)
- LightGBM on log(rate per mile): handles non-linear distance curve, interactions and missing values.
- Biggest lesson: loss function. Squared error on all rows had 3.6% median error; L1 or dropping extremes gets ~1.7%.
- Final = blend of L1 model and extremes-removed model, 3 seeds. Gain from blending is small; I chose it for stability.

**2:15 - Code walkthrough (30s)**
- `src/features.py`: cleaning and label-free features, including the daily market aggregates.
- `src/validate.py`: the fold loop and experiment table.
- `src/train_predict.py`: final fit, writes `validation_predictions.csv` and the December file, which `score.py` turns into the chart.
- Mention the December assumption: market columns come from the daily means in validation.csv.

**2:45 - Close (10s)**
"Everything is in the repo with run instructions. Thanks for watching."
