"""Build and execute notebooks/01_data.ipynb and notebooks/02_models.ipynb (outputs are real)."""

import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = "import warnings, json\nwarnings.filterwarnings('ignore')\nimport numpy as np, pandas as pd, matplotlib\nget_ipython().run_line_magic('matplotlib', 'inline')\nimport matplotlib.pyplot as plt\nplt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})"

nb1 = nbf.v4.new_notebook()
nb1.cells = [
    md("# 01 — Data: AutoScout24 Germany listings\n\nSource: Kaggle *Germany Cars Dataset* (`ander289386/cars-germany`), **CC0: Public Domain**, published June 2021: listings scraped from AutoScout24 for cars first registered 2011–2021. We use the published file; we do not scrape anything ourselves.\n\n**These are asking prices in 2021**, not sale prices."),
    code(SETUP + "\nfrom autoval.data import load_raw, clean\nraw = load_raw()\nraw.head()"),
    md("## Columns\n| column | meaning |\n|---|---|\n| mileage | odometer, km |\n| make, model | manufacturer and model as listed |\n| fuel | fuel type (11 values, grouped to 5) |\n| gear | Manual / Automatic / Semi-automatic (merged into Automatic) |\n| offerType | Used, Pre-registered, Demonstration, Employee's car, New |\n| price | asking price, € |\n| hp | power, PS |\n| year | year of first registration |\n\nThere is **no body type, trim, colour, condition or accident history** in the data."),
    code("print(raw.shape)\nraw.isna().sum()"),
    md("## Cleaning — rows after each step"),
    code("log = []\ndf = clean(raw, log)\npd.DataFrame(log, columns=['step', 'rows']).assign(removed=lambda t: (-t.rows.diff()).fillna(0).astype(int))"),
    code("df.describe().round(1)"),
    md("## Price distribution (log scale)"),
    code("fig, ax = plt.subplots(figsize=(8, 3.5))\nax.hist(np.log10(df.price), bins=80, color='#2b8a5e')\nax.set_xticks([3, 3.5, 4, 4.5, 5]); ax.set_xticklabels(['€1k', '€3.2k', '€10k', '€32k', '€100k'])\nax.set_title('Asking price'); ax.set_ylabel('listings'); plt.show()\nprint('median €%.0f, mean €%.0f' % (df.price.median(), df.price.mean()))"),
    md("## Depreciation by age for the biggest makes (median price)"),
    code("top = df.make.value_counts().head(8).index\nfig, ax = plt.subplots(figsize=(8, 4.5))\nfor m in top:\n    s = df[(df.make == m) & (df.offer == 'Used')].groupby('age').price.median()\n    ax.plot(s.index, s.values, marker='o', ms=3, label=m)\nax.set_yscale('log'); ax.set_xlabel('age (years, 2021 minus first registration)'); ax.set_ylabel('median price (€, log)'); ax.legend(ncol=2, fontsize=8); plt.show()"),
    md("## Mileage effect (VW Golf, 4–6 years old)"),
    code("g = df[(df.model == 'Golf') & df.age.between(4, 6)]\nfig, ax = plt.subplots(figsize=(8, 3.5))\nax.scatter(g.mileage / 1000, g.price, s=6, alpha=0.4)\nb = g.groupby(pd.cut(g.mileage, range(0, 260001, 20000))).price.median()\nax.plot([i.mid / 1000 for i in b.index], b.values, c='k', lw=2, label='median per 20k km')\nax.set_xlabel('mileage (1000 km)'); ax.set_ylabel('price (€)'); ax.legend(); plt.show()"),
    md("## Fuel mix by first-registration year"),
    code("mix = pd.crosstab(df.year, df.fuel, normalize='index')\nmix.plot.area(figsize=(8, 3.5), cmap='tab10', alpha=0.85).legend(fontsize=8, loc='upper left')\nplt.ylabel('share of listings'); plt.show()"),
    md("Note: the dataset has ~4,000 listings per registration year by construction, so the year distribution says nothing about the market."),
    code("df.to_parquet('../data/processed.parquet', index=False)\nprint(len(df), 'rows saved')"),
]

nb2 = nbf.v4.new_notebook()
nb2.cells = [
    md("# 02 — Models, intervals and explanations\n\nAll numbers come from `reports/metrics.json`, produced by `python -m autoval.train`:\n* **Grouped split**: listings with identical make/model/year/km/power (a re-listed car) are kept on the same side; 20 % held out as the test set.\n* **5-fold grouped CV** on the training set for model comparison, then a single evaluation on the test set.\n* Targets are log prices; errors are reported in euros."),
    code(SETUP + "\nimport joblib\nr = json.load(open('../reports/metrics.json'))\nr['data']"),
    md("## Results"),
    code("cv = pd.DataFrame(r['cv']).T[['mae', 'mae_sd']].rename(columns={'mae': 'CV MAE €', 'mae_sd': 'CV MAE sd'})\nte = pd.DataFrame(r['test']).T.rename(columns={'mae': 'test MAE €', 'median_ae': 'test median AE €', 'mape': 'test MAPE %', 'r2': 'test R²'})\ncv.join(te).round(3)"),
    md("## Prediction interval (target 80 %)\nLightGBM quantile models (p10, p90) are fitted on 85 % of the training set; the other 15 % calibrates a conformal correction (CQR) so the interval actually covers 80 %."),
    code("pd.Series(r['interval'])"),
    md("## What drives price\nExact Shapley values of the seven user inputs, in euros (mean absolute value over 150 test cars):"),
    code("pd.Series(r['shapley_mean_abs_eur']).sort_values(ascending=False).round(0)"),
    md("Cross-check with the `shap` library (TreeSHAP, log-price scale) on the model's own nine features:"),
    code("import shap\nfrom autoval.model import Valuator\nval = joblib.load('../models/valuator.joblib')\ntest = pd.read_parquet('../data/test.parquet').sample(1000, random_state=0)\nX = val.encoder.transform(test)\nsv = shap.TreeExplainer(val.q50.booster_).shap_values(X)\nimp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values()\nimp.plot.barh(figsize=(7, 3.5), color='#2b8a5e', title='mean |SHAP| (log price)'); plt.show()"),
    md("## One car, explained"),
    code("car = dict(make='Volkswagen', model='Golf', year=2016, mileage=90000, hp=110, fuel='Petrol', gear='Manual', offer='Used')\np = val.predict([car]).iloc[0]\nbase, phi = val.shapley(car)\nprint(f'range €{p.low:,.0f} – €{p.high:,.0f}, most likely €{p.likely:,.0f}')\nprint(f'start €{base:,.0f}')\nfor k, v in sorted(phi.items(), key=lambda t: -abs(t[1])):\n    print(f'  {k:11s} {v:+9,.0f}')\nprint(f'sum €{base + sum(phi.values()):,.0f}')"),
    md("## Limitations\n* 2021 **asking** prices; sale prices are lower and the used market rose sharply after 2021.\n* No condition, trim, equipment, accident history or body type.\n* Rare models (< 15 listings) are pooled per make.\n* The interval is calibrated on average; for rare or very expensive cars it is less reliable."),
]
for name, nb in (("01_data", nb1), ("02_models", nb2)):
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()
    nbf.write(nb, f"notebooks/{name}.ipynb")
    print("executed", name)
