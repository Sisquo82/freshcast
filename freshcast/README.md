# 🍓 Fresh Forecast

A guided, foolproof time series forecasting web app for **B2B fresh-produce demand**.
It walks any user, from supply chain to sales to finance, hand in hand from raw
data to a real forecast, explaining the "why" at every step in plain language
while still exposing the proper theory for power users.

Built with **Streamlit** so it runs anywhere and publishes in minutes.

## What works today (Step 1)

Load data (a crafted sample or your own CSV) → automatic **health check** → preview.
The health check is the foolproof gatekeeper: it detects missing dates, duplicates,
blanks, negatives, outliers-in-waiting, spacing, and length, and explains each
finding in one sentence with a suggested fix.

Coming next: guided EDA, stationarity and seasonality checks, then forecasting
with models matched to the shape of your data.

## Run it locally

```bash
git clone <your-repo-url>
cd freshcast
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at `http://localhost:8501`.

## Publish it for free (so others can play with it)

1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo, and
   point it at `app.py`.
3. Streamlit Community Cloud installs `requirements.txt` and gives you a public URL.

## The sample datasets

Each series is engineered so that ONE concept is impossible to miss. Regenerate
any time with `python -m freshcast.datagen`.

| Dataset | Engineered trait | Feature it showcases |
|---|---|---|
| `strawberries_clean` | Trend + strong yearly season, mild noise | Decomposition, seasonal baseline forecast |
| `bananas_weekly_pattern` | Weekday high, weekend low | Weekly seasonality, ACF spike at lag 7 |
| `avocados_promo` | Promo spikes + `promo` flag + price | Exogenous factors, intervention effects |
| `blueberries_dirty` | Gaps, duplicates, outliers, negatives, blanks | The validation and cleaning step |
| `dragonfruit_intermittent` | Mostly zeros, lumpy orders | Intermittent demand, why MAPE breaks |
| `oranges_structural_break` | Permanent level jump mid-history | Changepoint detection, extrapolation traps |
| `mangoes_multiplicative` | Seasonal swing grows with level | Additive vs multiplicative, log transform |
| `lemons_stationary` | Flat, mean-reverting noise | Stationarity, the contrast to a trending series |

## Your own data

Bring a CSV with a **date column** and a **quantity column**. Common header names
(`date`, `ds`, `quantity`, `qty`, `sales`, `demand`, `units`) are auto-detected,
so you usually do not need to rename anything.

## Project layout

```
freshcast/
├── app.py                 # Streamlit entry point
├── requirements.txt
├── freshcast/
│   ├── ingest.py          # CSV load + validation (the gatekeeper)
│   └── datagen.py         # sample data generator
└── data/samples/          # the 8 crafted CSVs (committed so the app runs out of the box)
```
