# CONTEXT — Auto-Valuator

## What this is
Used-car fair-price estimator for Germany: static site on GitHub Pages (model runs in the browser) + FastAPI service ready for HF Spaces/Railway + notebooks.

## History
- Until Dec 2026: the repo was only a README claiming 5 regression models and R² > 0.85 (also on Krish's CV) — nothing backed it.
- 2026-12-06 (brief 10): built for real on the Kaggle "Germany Cars Dataset" (AutoScout24, CC0, 2011–2021 registrations): cleaning with logged row counts, grouped split, 6 models compared (5-fold grouped CV + test), LightGBM quantile models + CQR interval (81.1 % coverage), exact Shapley values in €, browser predictor verified against Python, 24 SEO depreciation pages, FastAPI + Dockerfile, pytest (7) + node tests (2), Playwright e2e.

## Numbers (reports/metrics.json)
Best model LightGBM: test MAE €1,650, R² 0.945. Shipped model: MAE €1,717, MAPE 10.3 %, R² 0.934. Baseline (median by make/model/age): MAE €3,044, R² 0.773.

## CV line the results support
"Built a used-car price estimator for Germany on 43,694 AutoScout24 listings: LightGBM with quantile regression and conformal calibration (test MAE €1,717, R² 0.93, 80 % range covering 81 % of held-out prices, vs €3,044 MAE for a make/model/age baseline), exact Shapley explanations, in-browser inference and a FastAPI service."
Remove "R² > 0.85 across 5 models" style claims from the CV until replaced with this.

## Needs Krish
- Optional: deploy the API (HF Spaces Docker or Railway) — the site doesn't need it.
- Newer data would make prices current; only use datasets with a clear licence (no scraping of mobile.de / AutoScout24).
