"""
Crafted sample datasets for the Fresh Forecast app.

Each series is engineered so that ONE time series concept is impossible to miss.
The point is teaching: when a user loads "avocados_promo", the promo spikes should
jump out; when they load "lemons_stationary", the flatness should be obvious.

All series are DAILY over 3 full years (2022-01-01 .. 2024-12-31) so that:
  * yearly seasonality has 3 complete cycles (needed for honest train/test splits),
  * weekly seasonality is visible (daily granularity),
  * there is enough history for every model family.

Base schema for every file: date, product, quantity_cases
(the promo file adds two extra columns to demonstrate exogenous inputs;
 the dirty file breaks the schema on purpose).

Reproducible: fixed seed. Run `python -m freshcast.datagen` to regenerate.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

SEED = 42
START = "2022-01-01"
END = "2024-12-31"


def _base_frame() -> pd.DataFrame:
    dates = pd.date_range(START, END, freq="D")
    t = np.arange(len(dates))
    doy = dates.dayofyear.to_numpy()
    dow = dates.dayofweek.to_numpy()  # Mon=0 .. Sun=6
    return pd.DataFrame({"date": dates, "t": t, "doy": doy, "dow": dow})


def _yearly(doy: np.ndarray, amp: float, peak_doy: int) -> np.ndarray:
    """Smooth yearly wave peaking near peak_doy."""
    return amp * np.sin(2 * np.pi * (doy - (peak_doy - 91.25)) / 365.25)


def _finish(df: pd.DataFrame, product: str, value: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame({
        "date": df["date"].dt.strftime("%Y-%m-%d"),
        "product": product,
        "quantity_cases": np.clip(np.round(value), 0, None).astype(int),
    })
    return out


# ----------------------------------------------------------------------------
# 1. Textbook: clear trend + strong yearly seasonality + mild noise.
#    Showcases: decomposition, trend/seasonality detection, SARIMA / Holt-Winters
#    baseline. This is the "everything behaves" reference series.
# ----------------------------------------------------------------------------
def strawberries_clean(df, rng):
    trend = 200 + 0.06 * df["t"].to_numpy()
    season = _yearly(df["doy"].to_numpy(), amp=130, peak_doy=160)  # early-summer peak
    noise = rng.normal(0, 9, len(df))
    return _finish(df, "strawberries", trend + season + noise)


# ----------------------------------------------------------------------------
# 2. Strong day-of-week pattern (B2B orders slump on weekends), faint yearly.
#    Showcases: weekly seasonality, ACF spike at lag 7, why "just average it" fails.
# ----------------------------------------------------------------------------
def bananas_weekly(df, rng):
    dow_mult = np.array([1.10, 1.15, 1.12, 1.06, 1.00, 0.55, 0.42])  # Mon..Sun
    base = 520 + 0.02 * df["t"].to_numpy()
    weekly = base * dow_mult[df["dow"].to_numpy()]
    faint_year = _yearly(df["doy"].to_numpy(), amp=25, peak_doy=200)
    noise = rng.normal(0, 12, len(df))
    return _finish(df, "bananas", weekly + faint_year + noise)


# ----------------------------------------------------------------------------
# 3. Baseline demand + promotion spikes, WITH a promo flag and price column.
#    Showcases: exogenous regressors / intervention analysis, and the CSV module
#    handling extra columns. Without the promo feature the spikes look "random".
# ----------------------------------------------------------------------------
def avocados_promo(df, rng):
    n = len(df)
    trend = 300 + 0.03 * df["t"].to_numpy()
    season = _yearly(df["doy"].to_numpy(), amp=60, peak_doy=40)  # winter/superbowl lean
    noise = rng.normal(0, 10, n)
    base = trend + season + noise

    promo = np.zeros(n, dtype=int)
    price = np.full(n, 3.20)
    # One promo week roughly every 5 weeks.
    for start in range(20, n, 35):
        end = min(start + 7, n)
        promo[start:end] = 1
        price[start:end] = 2.40
    uplift = np.where(promo == 1, base * 0.85, 0.0)  # promo nearly doubles demand
    value = np.clip(np.round(base + uplift), 0, None).astype(int)

    out = pd.DataFrame({
        "date": df["date"].dt.strftime("%Y-%m-%d"),
        "product": "avocados",
        "quantity_cases": value,
        "promo": promo,
        "unit_price": np.round(price, 2),
    })
    return out


# ----------------------------------------------------------------------------
# 4. Deliberately DIRTY data: gaps, duplicates, outliers, negatives, blanks,
#    out-of-order rows. Showcases: the validation module and cleaning step.
# ----------------------------------------------------------------------------
def blueberries_dirty(df, rng):
    season = _yearly(df["doy"].to_numpy(), amp=90, peak_doy=210)
    base = 160 + season + rng.normal(0, 8, len(df))
    frame = _finish(df, "blueberries", base)
    frame["quantity_cases"] = frame["quantity_cases"].astype(float)

    idx = np.arange(len(frame))

    # (a) stockout outliers: sudden near-zero drops
    for pos in [95, 96, 300, 640]:
        frame.loc[pos, "quantity_cases"] = 2
    # (b) data-error spikes: 8x jumps
    for pos in [200, 470, 815]:
        frame.loc[pos, "quantity_cases"] *= 8
    # (c) negative values (impossible for demand)
    for pos in [150, 560]:
        frame.loc[pos, "quantity_cases"] = -30
    # (d) blank / missing quantities
    for pos in [50, 51, 400, 900]:
        frame.loc[pos, "quantity_cases"] = np.nan
    # (e) drop ~4% of dates to create gaps
    drop = rng.choice(idx[10:-10], size=int(0.04 * len(frame)), replace=False)
    frame = frame.drop(index=drop).reset_index(drop=True)
    # (f) duplicate a handful of dates
    dups = frame.iloc[[120, 121, 350]].copy()
    frame = pd.concat([frame, dups], ignore_index=True)
    # (g) shuffle a small tail so rows are out of chronological order
    tail = frame.tail(40).sample(frac=1.0, random_state=SEED)
    frame = pd.concat([frame.iloc[:-40], tail], ignore_index=True)

    return frame


# ----------------------------------------------------------------------------
# 5. Intermittent demand: mostly zeros with occasional lumpy orders.
#    Showcases: intermittent-demand methods (Croston), and why MAPE breaks on zeros.
# ----------------------------------------------------------------------------
def dragonfruit_intermittent(df, rng):
    n = len(df)
    order_day = rng.random(n) < 0.18  # ~18% of days have an order
    sizes = rng.integers(5, 45, n)
    value = np.where(order_day, sizes, 0)
    return _finish(df, "dragonfruit", value)


# ----------------------------------------------------------------------------
# 6. Structural break: a level shift partway (a big new customer signs).
#    Showcases: changepoint / regime detection, why naive extrapolation misleads.
# ----------------------------------------------------------------------------
def oranges_structural_break(df, rng):
    season = _yearly(df["doy"].to_numpy(), amp=45, peak_doy=20)
    level = np.where(df["date"] >= pd.Timestamp("2023-07-01"), 470, 250)
    noise = rng.normal(0, 11, len(df))
    return _finish(df, "oranges", level + season + noise)


# ----------------------------------------------------------------------------
# 7. Multiplicative seasonality: seasonal swing grows with the level.
#    Showcases: additive vs multiplicative choice, log / variance-stabilizing transform.
# ----------------------------------------------------------------------------
def mangoes_multiplicative(df, rng):
    level = 120 + 0.18 * df["t"].to_numpy()  # steadily growing business
    season_frac = 0.45 * np.sin(2 * np.pi * (df["doy"].to_numpy() - 68) / 365.25)
    noise = rng.normal(0, 0.05, len(df))
    value = level * (1 + season_frac + noise)
    return _finish(df, "mangoes", value)


# ----------------------------------------------------------------------------
# 8. Stationary: constant mean, mean-reverting noise, no trend, no yearly wave.
#    Showcases: what "stationary" looks like, ADF/KPSS passing, contrast with #1.
# ----------------------------------------------------------------------------
def lemons_stationary(df, rng):
    n = len(df)
    x = np.zeros(n)
    x[0] = 150
    phi = 0.35
    for i in range(1, n):
        x[i] = 150 + phi * (x[i - 1] - 150) + rng.normal(0, 14)
    return _finish(df, "lemons", x)


GENERATORS = {
    "strawberries_clean": strawberries_clean,
    "bananas_weekly_pattern": bananas_weekly,
    "avocados_promo": avocados_promo,
    "blueberries_dirty": blueberries_dirty,
    "dragonfruit_intermittent": dragonfruit_intermittent,
    "oranges_structural_break": oranges_structural_break,
    "mangoes_multiplicative": mangoes_multiplicative,
    "lemons_stationary": lemons_stationary,
}


def generate_all(out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    df = _base_frame()
    written = []
    for name, fn in GENERATORS.items():
        rng = np.random.default_rng(SEED)  # per-series seed for stable output
        frame = fn(df, rng)
        path = os.path.join(out_dir, f"{name}.csv")
        frame.to_csv(path, index=False)
        written.append(path)
    return written


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target = os.path.join(here, "data", "samples")
    paths = generate_all(target)
    for p in paths:
        print("wrote", p)
