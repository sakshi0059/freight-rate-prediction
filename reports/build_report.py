"""Builds reports/freight_rate_report.pdf from the saved CV results and figures.
    python reports/build_report.py      (needs reportlab: pip install -r requirements-report.txt)
Run `python -m freight_rate.evaluate`, `python -m freight_rate.eda`, `python -m freight_rate.predict`
and `python score.py ...` first."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
TEAL = colors.HexColor("#064A56")

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.4, leading=12.6, spaceAfter=5, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#455A60"))
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=18, textColor=TEAL, spaceAfter=2)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=TEAL, spaceBefore=9, spaceAfter=4)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
cell = ParagraphStyle("cell", parent=body, fontSize=8.2, leading=10.2, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")


def P(t, s=body): return Paragraph(t, s)
def B(t): return Paragraph(t, bullet, bulletText="\u2022")


def table(rows, widths, header=True, bold_row=None):
    data = [[Paragraph(str(c), cellb if (header and i == 0) or i == bold_row else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B8C7CA")),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header: st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3EEF0")))
    if bold_row: st.append(("BACKGROUND", (0, bold_row), (-1, bold_row), colors.HexColor("#F2F8F0")))
    t.setStyle(TableStyle(st))
    return t


def img(path, width):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(str(path), width=width, height=width * h / w)


s = pd.read_csv(REP / "cv_results_summary.csv").set_index(["model", "subset"])
ch = pd.read_csv(REP / "city_holdout.csv").set_index("setting")
g = lambda m, sub, k: s.loc[(m, sub), k]
names = list(dict.fromkeys(s.index.get_level_values(0)))
final = [n for n in names if n.startswith("6 FINAL")][0]

story = [P("Freight Rate Prediction: Approach and Validation Report", h1),
         P("Machine Learning Engineer assessment (Spotter) &nbsp;|&nbsp; Candidate: Sakshi", small), Spacer(1, 4)]

story += [P("1. Summary", h2),
          P(f"The task is to predict <b>posted_rate</b> for 12,000 loads dated Nov-Dec 2025 using 48,000 labeled loads from Jan-Oct 2025. "
            f"Because validation lies entirely <i>after</i> the labeled period, I validated <b>forward in time</b>, never with a random split. "
            f"The final model predicts log($ per mile) as a <b>linear term for the daily market index and a time drift</b> plus <b>gradient boosting</b> "
            f"on distance, equipment, weight, quote_signal and geography. Averaged over three train-on-the-past / predict-the-next-two-months folds it reaches "
            f"<b>MAE ${g(final,'clean labels','MAE'):.1f}</b> and <b>median error {g(final,'clean labels','MedAPE')*100:.1f}%</b> on loads with valid labels, "
            f"versus ${g(names[0],'clean labels','MAE'):.1f} ({g(names[0],'clean labels','MedAPE')*100:.1f}%) for a naive $/mile baseline. "
            f"Cities never seen in training cost only about 0.1 percentage points of median error.")]

story += [P("2. Data exploration and data-quality handling", h2),
          P("The table lists what I found and what I did. Every number is reproduced by <font face='Courier'>python -m freight_rate.eda</font>.")]
dq = [["Finding", "Evidence", "Handling"],
      ["Validation is a different period", "Train Jan 1-Oct 31; validation Nov 1-Dec 31", "Forward-in-time validation; no month feature (December never seen)"],
      ["Unseen cities", "8 of 72 validation cities (Chicago, Charlotte, ...) are not in train; 12.1% of rows", "Coordinates and distance instead of city identity; city-holdout test"],
      ["Negative weights", "292 train / 145 validation rows; magnitudes stop at exactly 47,500", "Treated as sign errors: abs()"],
      ["Missing weight", "300 rows (0.6%)", "Median weight for that equipment type (train only) + missing flag"],
      ["Missing market_index", "374 rows (0.8%). It is a <i>daily</i> signal: std within a day 0.025 vs 0.168 overall", "Filled with the same-day median"],
      ["Corrupted labels", "677 rows (1.4%): $/mile is 0.17-0.41x or 2-5x that of comparable loads. No rows between 0.65-0.8x or 1.6-2.0x", "Excluded from training (thresholds 0.65 / 1.75 sit in the empty gap); reported separately in metrics"],
      ["Distance 'inflation'", "214 rows have distance &gt; 1.5x straight-line, but they are short lanes (median 89 mi; distance floor is 70)", "Left unchanged. The listed distance predicts rate better than a lane-median one (held-out MAE $39 vs $52)"],
      ["Coordinates", "Some points are geographically off, but each city has one consistent pair", "Used as relative geography only"],
      ["Weight capped", "1,204 rows sit at the 47,500 cap", "Kept; noted as a limitation"]]
story += [table(dq, [1.25 * inch, 3.0 * inch, 2.85 * inch]), Spacer(1, 6),
          P("<b>Main relationships.</b> $/mile falls steeply with distance (about $2.87 under 150 miles vs $1.91 over 2,000), and Reefer &gt; Flatbed &gt; Dry Van. "
            "After removing those effects, the <b>daily rate level tracks market_index</b> (R<super>2</super> 0.51 on daily means) and also <b>drifts upward over 2025</b>; "
            "together they explain 87% of day-to-day variation. quote_signal has a U-shaped effect: loads with unusually low or high quotes pay about 2.5% more.")]
story += [Table([[img(REP / "figures/label_ratio.png", 3.5 * inch), img(REP / "figures/level_vs_market.png", 3.5 * inch)]], colWidths=[3.55 * inch, 3.55 * inch])]

story += [P("3. Train / validation split", h2),
          P("The final predictions extrapolate two months into the future, so each fold mimics that: <b>train on the past, predict the next two months</b>."),
          table([["Fold", "Train", "Test"], ["1", "Jan-Apr", "May-Jun"], ["2", "Jan-Jun", "Jul-Aug"], ["3", "Jan-Aug", "Sep-Oct"]], [0.8 * inch, 1.4 * inch, 1.4 * inch]),
          Spacer(1, 4),
          B("A random K-fold would let the model see neighbouring days of the same market conditions and look far better than it will on November-December."),
          B("Imputation statistics (median weight by equipment) are computed on each fold's training part only; daily market_index uses features only, never labels; rolling features look backwards."),
          B("Corrupted labels are kept in the test folds and reported as 'all rows'. I also report 'clean labels' because they inflate RMSE (about $630) for every model and hide differences between models."),
          B(f"<b>City holdout</b>: I trained without 8 random cities and tested Sep-Oct loads touching them (5 random draws). MAE ${ch.loc['cities never seen in training','MAE']:.1f} vs "
            f"${ch.loc['trained with those cities','MAE']:.1f} when the cities are known (median error {ch.loc['cities never seen in training','MedAPE']*100:.2f}% vs {ch.loc['trained with those cities','MedAPE']*100:.2f}%).")]

rows = [["Model (mean of 3 folds)", "MAE all", "MAE clean", "MAPE clean", "Median APE clean"]]
for n in names:
    rows.append([n, f"${g(n,'all rows','MAE'):.1f}", f"${g(n,'clean labels','MAE'):.1f}", f"{g(n,'clean labels','MAPE')*100:.2f}%", f"{g(n,'clean labels','MedAPE')*100:.2f}%"])
fi = names.index(final) + 1
story += [P("4. Model and results", h2),
          P("All models predict log($/mile) and multiply back by distance. I compared them step by step; each step is a decision backed by the table."),
          table(rows, [3.0 * inch, 0.8 * inch, 0.9 * inch, 1.0 * inch, 1.4 * inch], bold_row=fi), Spacer(1, 5),
          B("<b>Putting market features inside the trees hurts</b> (row 3, MAE $93.7 vs $59.7 without them). Day-level values are almost unique per day, so trees memorise day-specific noise that does not carry into new months."),
          B("<b>A linear term fixes this</b> and extrapolates sensibly. Adding the time drift (row 5 to row 6) is the biggest single gain, cutting MAE from $58.7 to $49.8."),
          B("<b>Ablations</b> (rows 6b-6d): quote_signal, weight and coordinates each matter; removing them raises MAE by $14.4, $9.6 and $5.0."),
          B("<b>Gradient boosting with absolute-error loss</b> is robust to the corrupted labels: training on raw labels costs only $0.9 MAE (row 6a). Dropping them is still cleaner and cheap."),
          B("Hyperparameters barely changed the result (variations within about $1 MAE), so I kept a simple, fast configuration.")]

dec = pd.read_csv(ROOT / "december_predictions.csv")
story += [KeepTogether([P("5. Fixed December chart (produced by the provided score.py)", h2),
          img(ROOT / "scorer_results/candidate_december.png", 5.6 * inch)]),
          P(f"Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Predictions range from ${dec.predicted_rate.min():.0f} to ${dec.predicted_rate.max():.0f}. "
            "Only the date changes, so the curve comes from the model's date-dependent terms: the daily market_index taken from validation.csv (it has a clear 7-day cycle) and the time drift. "
            "quote_signal is a per-load value that the chart file does not provide, so it is held at its training median (2.05).")]

story += [P("6. Limitations and risks", h2),
          B("The time drift is extrapolated about two months past the last label. If the 2025 upward drift (about +6% from January to October) flattens or reverses, predictions will be slightly high."),
          B("There is no previous December in the data, so any holiday or Q4 seasonality that market_index does not capture (for example Christmas week) is not modelled."),
          B("Corrupted labels likely exist in the validation set too (about 1.4%) and cannot be predicted; error metrics that square errors will be dominated by them."),
          B("The final scoring metric is not stated. The model targets the typical load (absolute-error loss); MAE, MAPE and median APE are all reported."),
          B("Weight is clipped at 47,500 lb in the data, so heavier loads cannot be distinguished.")]

story += [P("7. Reproduce", h2),
          P("<font face='Courier' size='8'>pip install -r requirements.txt<br/>"
            "# put the four CSVs in data/ (train_test.csv, validation.csv, validation_predictions_template.csv, december_chart_inputs.csv)<br/>"
            "python -m freight_rate.evaluate &nbsp;&nbsp;# validation experiments (about 3 min)<br/>"
            "python -m freight_rate.predict &nbsp;&nbsp;&nbsp;# fits final model, writes the two prediction files<br/>"
            "python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv</font>")]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#6B7F84"))
    c.drawRightString(letter[0] - 0.7 * inch, 0.45 * inch, f"Page {d.page}"); c.restoreState()


doc = SimpleDocTemplate(str(REP / "freight_rate_report.pdf"), pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                        topMargin=0.65 * inch, bottomMargin=0.7 * inch, title="Freight Rate Prediction Report", author="Sakshi")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", REP / "freight_rate_report.pdf")
