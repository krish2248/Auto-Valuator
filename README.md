# Auto-Valuator

**What is a fair price for this used car in Germany?** Pick make, model, year, mileage and power add scratches, dents, windscreen damage and wear, and get a fair-price range for today, a verdict on a listing's asking price, the reasons in euros, and a depreciation curve.

**Live:** https://krish2248.github.io/Auto-Valuator/ — the model runs in your browser, no server.

![Screenshot](docs/screenshot.png)

## From inputs to price
```mermaid
flowchart LR
  A[Make, model, year,<br/>mileage, power, fuel] --> B[LightGBM<br/>2021 price range]
  B --> C[Market change<br/>2021 to 2026: x 1.09]
  C --> D[Condition<br/>repair bill and wear]
  D --> E[Fair range today]
```

**Example:** Honda Jazz, 2015, petrol, manual, 99 hp, 150,000 km

| Step | Most likely | Range |
|---|---:|---:|
| In good condition | €7,500 | €6,100 – €10,600 |
| Scratches on several panels, a parking dent, cracked windscreen, worn inside | €5,200 | €4,300 – €7,400 |

## Prices today
The training data is from 2021. Six common models were compared with their average asking price on AutoUncle in 2026, at the same first-registration year and mileage. The ratios run from 0.93 to 1.30 with a geometric mean of **1.09**. That factor is applied to every car, and the range is widened by the spread between models ([`web/market.js`](web/market.js)). Six models is a small sample: treat it as a correction, not a new model.

## Condition
The dataset has no damage information, so condition is a rule on top of the model. Scratches, dents and windscreen take off a typical German repair bill, based on price ranges from [ADAC](https://www.adac.de/rund-ums-fahrzeug/reparatur-pflege-wartung/reparatur-rueckruf/smart-repair/), [Auto Bild](https://www.autobild.de/artikel/beulendoktor-13943265.html) and [TÜV SÜD](https://www.tuvsud.com/de-de/presse-und-medien/2026/juli/rund-ein-drittel-der-glasschaeden-sind-reparabel). Wear and tear (+5 % to −15 %) is a rule of thumb. Total damage is capped at 45 % of the price.

## Data
[Germany Cars Dataset](https://www.kaggle.com/datasets/ander289386/cars-germany) on Kaggle — 46,405 AutoScout24 listings of cars first registered 2011–2021, published June 2021, licence **CC0 (public domain)**. Nothing was scraped for this project. After cleaning (every step and row count in [`notebooks/01_data.ipynb`](notebooks/01_data.ipynb)): **43,694 listings, 33 makes, 386 models**. Columns: make, model, year, mileage, power, fuel, gearbox, offer type, price — no body type, trim, condition or accident history.

## Results
Grouped split (a re-listed car can't be in both train and test): 34,963 training listings, 8,731 test listings. Targets are log prices; errors in euros on the test set ([`notebooks/02_models.ipynb`](notebooks/02_models.ipynb), [`reports/metrics.json`](reports/metrics.json)).

| Model | Test MAE | Median error | MAPE | R² | 5-fold grouped CV MAE |
|---|---:|---:|---:|---:|---:|
| Median price by make, model and age | €3,044 | €1,470 | 18.4 % | 0.773 | €3,107 ± 58 |
| Ridge regression (log price) | €1,954 | €975 | 11.5 % | 0.916 | €1,981 ± 48 |
| Random forest | €1,970 | €998 | 12.0 % | 0.928 | €2,033 ± 38 |
| CatBoost | €1,761 | €872 | 10.4 % | 0.940 | €1,812 ± 38 |
| LightGBM (log price) | €1,650 | €849 | 10.1 % | 0.945 | €1,701 ± 41 |
| LightGBM quantile p50 | €1,688 | €856 | 10.2 % | 0.936 | €1,734 ± 46 |
| **Shipped model** (p50, fitted on 85 % of training data) | **€1,717** | **€856** | **10.3 %** | **0.934** | — |

**Price range:** LightGBM p10/p90 quantile models cover only 71.6 % of test prices on their own; a conformal correction (CQR) fitted on the held-out 15 % of the training data brings coverage to **81.1 %** (target 80 %), with a median width of 32 % of the price.

**Explanations:** exact Shapley values of the seven inputs, in euros, against 40 random listings (128 coalitions, computed in the browser). Average absolute effect on test cars: power €4,438, year €3,694, make & model €2,785, mileage €2,325, gearbox €1,248, fuel €499, offer type €162. TreeSHAP on the model's own features is in the notebook.

The browser evaluates the exported LightGBM trees (`web/predictor.js`); a test checks it matches the Python model (`npm test`).

## Limitations
- **Asking prices**, not sale prices, learned in 2021 and corrected to 2026 with six benchmarks.
- No cars first registered after 2021.
- Trim, equipment and accident history are unknown to the model.
- Models with fewer than 15 listings are pooled per make ("Other BMW models").

## Run
```bash
uv sync --all-extras
uv run python -m autoval.data      # clean → data/processed.parquet
uv run python -m autoval.train     # CV, test metrics, interval → reports/metrics.json, models/
uv run python -m autoval.export    # → web/model.json
uv run python -m autoval.pages     # → web/cars/*/ (24 depreciation guides) + sitemap
uv run pytest && npm test
python -m http.server -d web 4173
```
API (FastAPI, `POST /predict`, `GET /health`): `uv run uvicorn api.main:app --port 7860`; `Dockerfile` targets Hugging Face Spaces (Docker) or Railway.

MIT licence.
