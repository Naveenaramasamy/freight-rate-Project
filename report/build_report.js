// Builds outputs/Freight_Rate_Report.docx  (run: node report/build_report.js from the repo root)
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, HeadingLevel,
  AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber,
} = require("docx");

const FONT = "Arial", TEAL = "064A56";
const W = 9360; // content width, US Letter with 1" margins

const p = (text, o = {}) => new Paragraph({ spacing: { after: 120 }, ...o, children: Array.isArray(text) ? text : [new TextRun({ text, font: FONT, size: 21 })] });
const b = (t) => new TextRun({ text: t, bold: true, font: FONT, size: 21 });
const r = (t) => new TextRun({ text: t, font: FONT, size: 21 });
const bullet = (children) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 80 }, children });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const border = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(widths, header, rows) {
  const cell = (t, w, head) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: TEAL, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: [new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 18, bold: head, color: head ? "FFFFFF" : "000000" })] })],
  });
  return new Table({
    width: { size: widths.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, widths[i], true)) }),
           ...rows.map((row) => new TableRow({ children: row.map((t, i) => cell(t, widths[i], false)) }))],
  });
}
const img = (path, w, ratio) => new Paragraph({ keepNext: true, alignment: AlignmentType.CENTER, spacing: { before: 80, after: 80 },
  children: [new ImageRun({ type: "png", data: fs.readFileSync(path), transformation: { width: w, height: Math.round(w / ratio) },
    altText: { title: path, description: path, name: path } })] });
const caption = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: t, italics: true, font: FONT, size: 18, color: "555555" })] });

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: "Freight Rate Prediction: Validation & Modelling Report", font: FONT })] }),
  p([r("Naveena  |  Machine Learning Engineer assessment  |  December 2026")]),

  h1("1. Summary"),
  p([r("The task is to predict "), b("posted_rate"), r(" for 12,000 loads in Nov-Dec 2025 using 48,000 labelled loads from Jan-Oct 2025. I model "),
     b("log(rate per mile)"), r(" with LightGBM and average two variants: an L1 (median) loss on all rows, and a squared-error loss on rows without extreme labels, each over 3 seeds. "),
     r("On the final time-based hold-out (train Jan-Aug, score Sep-Oct) the model reaches a median absolute percentage error of 1.9% and an MAE of about $106, against 6.8% and $229 for a naive benchmark. "),
     r("Around 1.4% of labels are extreme values that no available feature explains; they set a floor on RMSE and mean-percentage metrics and shaped the loss and metric choices below.")]),

  h1("2. Data exploration and data-quality issues"),
  table([2300, 3500, 3560], ["Finding", "Evidence", "Treatment"], [
    ["Train and validation are different periods", "Train is Jan-Oct, validation is Nov-Dec; no date overlap", "Time-ordered validation only; no month or season feature, since it cannot be learned for unseen months"],
    ["Negative weights", "292 train rows (0.6%); |weight| is never below 5,000, so these are sign errors", "Take the absolute value and keep a flag"],
    ["Missing values", "weight: 300 train / 165 validation; market_index: 374 train / 249 validation", "Weight left as NaN for LightGBM plus a flag; missing market_index filled with that day's mean plus a flag"],
    ["Noisy market_index", "Readings vary around a clear daily level; the daily mean has a weekly cycle", "Added the daily mean (label-free) and each row's deviation from it"],
    ["Noisy row distance", "Distance varies by a few percent around each lane's typical value", "Kept it (rate depends on it) and added great-circle distance and the distance ratio"],
    ["Extreme labels", "About 1.4% of rows have rate per mile above 4 or below 1.2 (typical is about 2.1), across all distances and equipment", "Unpredictable from features. Robust losses (L1 / Huber, or removing them from training) and metrics reported on all rows and on non-extreme rows"],
    ["New cities", "Some validation lanes include cities not in training", "No city-ID features; latitude, longitude and bearing used instead. Checked with an unseen-city hold-out"],
  ]),
  p("", { spacing: { after: 60 } }),
  p([r("Other patterns that drove the design: rate per mile falls with distance (about $2.80 under 200 miles to about $1.87 beyond 2,500), rises modestly with weight, and varies with equipment (Reefer > Flatbed > Dry Van) and with a weekly cycle in the market level.")]),

  h1("3. How the data was split and validated"),
  p([r("The real task is to train on everything up to October and predict the following two months, so I mirror that with "),
     b("expanding-window, time-based folds"), r(": each fold trains only on data before a cutoff and is scored on the next two months. Random K-fold was rejected on purpose. Loads from the same day share the same market state, so a random split puts same-day neighbours in both train and test, leaks that day-level signal and overstates accuracy. Daily market aggregates are computed only from feature columns (never labels), exactly as they can be at prediction time.")]),
  table([1000, 2700, 1300, 1450, 1450, 1460], ["Fold", "Validated on", "Rows", "MdAPE", "MAE ($)", "Baseline MAE ($)"], [
    ["1", "2025-03-01 to 2025-04-30", "9,855", "2.06%", "213", "191"],
    ["2", "2025-05-01 to 2025-06-30", "9,696", "0.93%", "83", "206"],
    ["3", "2025-07-01 to 2025-08-31", "9,671", "2.01%", "129", "223"],
    ["4 (final)", "2025-09-01 to 2025-10-31", "9,523", "1.94%", "106", "229"],
  ]),
  caption("Blend model on all labelled rows. Baseline = distance x median rate per mile by equipment."),
  p([r("Fold 1 is the weakest and I investigated why: it trains on Jan-Feb only, when the daily market level never exceeded 1.13, then is scored on Mar-Apr, when it reaches 1.37. Tree models cannot extrapolate beyond the range they have seen, so the model under-predicts as the market rises (its median error is still about 3x better than the baseline, but its MAE is slightly worse). This is a real limitation of the approach, and I checked that it does not apply to the actual test period: every Nov-Dec day (market level 0.82-1.05) lies inside the 0.77-1.40 range of the full training data. Fold 4 is the headline number because it has the most training data and is closest to the real test period. "),
     r("A second check hides every lane touching 8 randomly chosen cities (3 draws) and scores those lanes in Sep-Oct: MdAPE 2.1%, MAE $112, close to the seen-city result, so the coordinate features generalise to new cities.")]),

  h1("4. Model choice"),
  p("Rates are roughly linear in distance but with a strongly non-linear rate-per-mile curve, plus interactions between equipment, market level and geography. Gradient-boosted trees capture these without hand-built interactions and handle missing values natively. Predicting log(rate per mile) makes the target comparable across lane lengths and turns the loss into a relative-error objective. Mean over the four folds:"),
  table([4400, 1000, 1000, 1000, 960, 1000], ["Experiment (all labels)", "MAE", "MedAE", "MAPE", "MdAPE", "RMSE"], [
    ["0 Baseline: median rate/mile by equipment", "212", "124", "10.6%", "6.8%", "637"],
    ["1 Ridge + splines (interpretable)", "145", "60", "6.6%", "2.9%", "626"],
    ["2 LightGBM, squared error, all rows", "163", "72", "7.4%", "3.6%", "633"],
    ["3 LightGBM, Huber, all rows", "134", "42", "6.2%", "1.9%", "625"],
    ["4 LightGBM, L1, all rows", "133", "38", "6.2%", "1.7%", "627"],
    ["5 LightGBM, squared error, extremes removed", "133", "39", "6.1%", "1.8%", "626"],
    ["6 Blend of 4 and 5 (final)", "133", "39", "6.1%", "1.7%", "626"],
  ]),
  p("", { spacing: { after: 60 } }),
  bullet([b("Robust loss matters most. "), r("Plain squared error on all rows is the worst boosted model (MdAPE 3.6%) because the extreme labels pull the fit; L1, Huber, or dropping extremes from training all roughly halve the median error.")]),
  bullet([b("The blend "), r("of the L1 and extremes-removed models is marginally best on every metric. The gain is small, so I treat it as a stability choice rather than a big win.")]),
  bullet([b("Tuning was a minor factor. "), r("Four configurations on the last two folds differed by under 2% in MAE; I kept the best (96 leaves, learning rate 0.02, 900 trees).")]),
  bullet([b("RMSE barely moves "), r("across any model (about $625-637) because it is dominated by the unpredictable extreme labels. If the grading metric were RMSE, the achievable gain from modelling is limited.")]),
  img("outputs/feature_importance.png", 270, 7 / 6),
  caption("Feature importance by gain. The per-load quote signal, distance and equipment lead, followed by the daily quote level."),

  h1("5. Hold-out diagnostics (Sep-Oct 2025)"),
  img("outputs/validation_plots.png", 620, 15 / 4.3),
  caption("Left: predicted vs actual. Centre: percentage-error distribution. Right: daily mean rate (non-extreme loads), actual vs predicted."),
  p("Nearly all loads sit on the diagonal; the off-diagonal points are the extreme labels. The daily-mean panel shows the model tracks the market level day by day, including its weekly cycle."),

  h1("6. December 2025 fixed-lane forecast"),
  img("scorer_results/candidate_december.png", 620, 1922 / 623),
  caption("Chart produced by the provided score.py. Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes."),
  p([r("Predictions range from about $773 to $811 (roughly $2.15-2.25 per mile) with a clear weekly cycle that follows the market level. "),
     b("Assumption: "), r("the December input file has no market_index or quote_signal, and a model fed only a date would have no signal. I therefore supplied the daily mean of those two columns from validation.csv, which covers every day of December (features only, no labels). Coordinates for the two cities come from the training data.")]),

  h1("7. Limitations and next steps"),
  bullet([r("The extreme labels (about 1.4%) cannot be predicted from the given columns, so mean-based metrics have a floor. If they come from a known process (for example spot-market surcharges), identifying it would be the biggest remaining gain.")]),
  bullet([r("The model leans on market_index and quote_signal. In production these must be available at quote time; if they arrive late, the daily aggregates would need a forecast instead.")]),
  bullet([r("Tree models cannot extrapolate: if the market level ever moved outside the range seen in training (as in fold 1), predictions would lag. Nov-Dec is inside the range, but this would need monitoring in production, or a model with a linear market-level term.")]),
  bullet([r("The model has never seen holiday-season dynamics (training has no Nov-Dec), so December accuracy may be somewhat worse than the hold-out suggests.")]),
  bullet([r("With more time: quantile models for prediction intervals, a check for per-lane drift, and monitoring of the market-level feature.")]),

  h1("8. Reproducing this work"),
  p([r("See README.md. In short: "), new TextRun({ text: "pip install -r requirements.txt; python src/validate.py; python src/train_predict.py; python score.py ...", font: "Courier New", size: 19 }), r(".")]),
];

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true, color: TEAL }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: TEAL }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, bottom: 1200, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Freight Rate Prediction | Naveena | Page ", font: FONT, size: 16, color: "777777" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "777777" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync("outputs/Freight_Rate_Report.docx", buf); console.log("report written"); });
