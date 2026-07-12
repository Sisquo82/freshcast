"""
CSV ingestion + validation: the foolproof gatekeeper.

Philosophy: never let a user forecast on a broken series without knowing it.
Every check returns a plain-language verdict (pass / warn / fail) with a short
"why it matters" and a suggested fix, so a non-technical user understands the
state of their data before a single model runs.

Framework-agnostic on purpose (pure pandas). The Streamlit layer just renders
whatever this returns, which keeps the logic testable on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import io

import numpy as np
import pandas as pd

# Common header names we try to auto-map, so users are not forced to rename columns.
DATE_HINTS = ["date", "ds", "day", "period", "timestamp", "week", "month"]
VALUE_HINTS = ["quantity_cases", "quantity", "qty", "value", "y", "demand",
               "sales", "units", "volume", "cases", "orders"]

PASS, WARN, FAIL = "pass", "warn", "fail"


@dataclass
class Check:
    name: str
    status: str          # pass / warn / fail
    message: str         # plain-language finding
    fix: str = ""        # what we did or what the user should do


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    date_col: Optional[str] = None
    value_col: Optional[str] = None
    inferred_freq: Optional[str] = None
    n_rows: int = 0

    def add(self, name, status, message, fix=""):
        self.checks.append(Check(name, status, message, fix))

    @property
    def ok(self) -> bool:
        """True when nothing hard-failed. Warnings still let the user proceed."""
        return all(c.status != FAIL for c in self.checks)

    @property
    def worst(self) -> str:
        if any(c.status == FAIL for c in self.checks):
            return FAIL
        if any(c.status == WARN for c in self.checks):
            return WARN
        return PASS


def _guess_column(columns, hints):
    lower = {c.lower().strip(): c for c in columns}
    for h in hints:
        if h in lower:
            return lower[h]
    for c in columns:                       # loose contains-match fallback
        cl = c.lower()
        if any(h in cl for h in hints):
            return c
    return None


def _infer_freq(dates: pd.Series) -> Optional[str]:
    """Best-effort frequency from the median gap between sorted unique dates."""
    d = pd.Series(pd.to_datetime(dates)).dropna().drop_duplicates().sort_values()
    if len(d) < 3:
        return None
    gap = d.diff().dropna().dt.days.median()
    return {1: "daily", 7: "weekly", 28: "monthly", 30: "monthly",
            31: "monthly", 90: "quarterly", 91: "quarterly"}.get(int(gap))


def load_and_validate(
    source,
    date_col: Optional[str] = None,
    value_col: Optional[str] = None,
    min_points: int = 30,
) -> tuple[Optional[pd.DataFrame], Report]:
    """
    Read a CSV (path or file-like or DataFrame), run every check, and return a
    cleaned two-column series (date, value) plus a Report.

    The cleaned frame is returned even when there are warnings, so the app can
    show a preview. It is None only on a hard failure.
    """
    report = Report()

    # --- read -------------------------------------------------------------
    try:
        if isinstance(source, pd.DataFrame):
            raw = source.copy()
        else:
            raw = pd.read_csv(source)
    except Exception as exc:  # noqa: BLE001
        report.add("File readable", FAIL,
                   "We could not open this file as a CSV.",
                   f"Check that it is a comma-separated file. Details: {exc}")
        return None, report
    report.add("File readable", PASS, f"Opened a table with {len(raw)} rows "
               f"and {len(raw.columns)} columns.")

    # --- locate columns ---------------------------------------------------
    date_col = date_col or _guess_column(raw.columns, DATE_HINTS)
    value_col = value_col or _guess_column(raw.columns, VALUE_HINTS)

    if date_col is None or value_col is None:
        report.add("Required columns", FAIL,
                   "We could not find a date column and a quantity column.",
                   "Tell us which column is the date and which is the value.")
        return None, report
    report.add("Required columns", PASS,
               f"Using '{date_col}' as the date and '{value_col}' as the value.")
    report.date_col, report.value_col = date_col, value_col

    df = raw[[date_col, value_col]].rename(
        columns={date_col: "date", value_col: "value"})

    # --- parse dates ------------------------------------------------------
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n_bad_dates = int(df["date"].isna().sum())
    if n_bad_dates == len(df):
        report.add("Dates valid", FAIL,
                   "None of the date entries could be understood as dates.",
                   "Use a format like YYYY-MM-DD.")
        return None, report
    if n_bad_dates > 0:
        report.add("Dates valid", WARN,
                   f"{n_bad_dates} rows had an unreadable date and were dropped.",
                   "We removed them so the timeline stays clean.")
        df = df.dropna(subset=["date"])
    else:
        report.add("Dates valid", PASS, "Every date was understood.")

    # --- parse values -----------------------------------------------------
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    n_blank = int(df["value"].isna().sum())
    if n_blank > 0:
        report.add("Values numeric", WARN,
                   f"{n_blank} rows had a blank or non-numeric value.",
                   "We flag these; the cleaning step can fill them by interpolation.")
    else:
        report.add("Values numeric", PASS, "Every value is a number.")

    # --- negatives --------------------------------------------------------
    n_neg = int((df["value"] < 0).sum())
    if n_neg > 0:
        report.add("No negative demand", WARN,
                   f"{n_neg} rows have a negative quantity, which is impossible "
                   "for demand.",
                   "Likely data-entry errors. Review or set them to missing.")
    else:
        report.add("No negative demand", PASS, "No negative quantities.")

    # --- duplicates -------------------------------------------------------
    n_dup = int(df["date"].duplicated().sum())
    if n_dup > 0:
        report.add("One row per date", WARN,
                   f"{n_dup} dates appear more than once.",
                   "We summed duplicates so each date has a single value.")
        df = df.groupby("date", as_index=False)["value"].sum()
    else:
        report.add("One row per date", PASS, "Each date appears once.")

    # --- order ------------------------------------------------------------
    if not df["date"].is_monotonic_increasing:
        report.add("Chronological order", WARN,
                   "Rows were not in date order.",
                   "We sorted them oldest to newest.")
        df = df.sort_values("date").reset_index(drop=True)
    else:
        report.add("Chronological order", PASS, "Rows are already in date order.")

    # --- length -----------------------------------------------------------
    report.n_rows = len(df)
    if len(df) < min_points:
        report.add("Enough history", FAIL,
                   f"Only {len(df)} usable points. Forecasting needs at least "
                   f"{min_points}.",
                   "Add more history before forecasting.")
        return df, report
    report.add("Enough history", PASS, f"{len(df)} usable points.")

    # --- frequency + gaps -------------------------------------------------
    freq = _infer_freq(df["date"])
    report.inferred_freq = freq
    if freq is None:
        report.add("Regular spacing", WARN,
                   "We could not detect a clear daily/weekly/monthly rhythm.",
                   "Mixed spacing can confuse seasonal models.")
    else:
        step = {"daily": "D", "weekly": "W", "monthly": "MS",
                "quarterly": "QS"}[freq]
        full = pd.date_range(df["date"].min(), df["date"].max(), freq=step)
        missing = len(full) - df["date"].nunique()
        if missing > 0:
            pct = 100 * missing / len(full)
            report.add("No missing dates", WARN,
                       f"Detected {freq} data with {missing} missing dates "
                       f"({pct:.1f}% gaps).",
                       "The cleaning step can insert and interpolate them.")
        else:
            report.add("No missing dates", PASS,
                       f"Detected {freq} data with a complete timeline.")

    # --- variance ---------------------------------------------------------
    if df["value"].nunique() <= 1:
        report.add("Series varies", FAIL,
                   "Every value is identical, so there is nothing to forecast.",
                   "Check the source export.")
        return df, report
    report.add("Series varies", PASS, "The series has real variation to model.")

    return df.reset_index(drop=True), report


def summarize(report: Report) -> str:
    """One-line headline for the UI banner."""
    return {
        PASS: "All clear. Your data looks healthy and ready.",
        WARN: "Usable, with a few things to know before you forecast.",
        FAIL: "Blocked. Fix the failing check(s) before continuing.",
    }[report.worst]
