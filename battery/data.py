"""Hourly PJM prices -> one row of 24 hourly prices per day (Eastern time)."""
import numpy as np
import pandas as pd

from .config import PNODE_ID, TZ


def parse_utc(text):
    """PJM timestamps come as ISO text from the API and as '12/1/2023 5:00:00 AM' from web downloads."""
    for fmt in ("ISO8601", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M"):
        try:
            t = pd.to_datetime(text, format=fmt)
            return t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")
        except (ValueError, TypeError):
            continue
    raise ValueError("unknown time format, e.g. " + str(text.iloc[0]))


def read_hourly(path, col="total_lmp_da"):
    """One price column of a PJM file, DOM node only, latest version of each hour, Eastern time."""
    df = pd.read_csv(path)
    if "pnode_id" in df:
        df = df[df["pnode_id"] == PNODE_ID]
    if "row_is_current" in df:
        df = df[df["row_is_current"].astype(str).str.upper().isin(["TRUE", "1"])]
    df = df.assign(time=parse_utc(df["datetime_beginning_utc"]).dt.tz_convert(TZ))
    return df.set_index("time")[col].sort_index()


def to_24_hours(v):
    """US daylight saving: a 23-hour day gets a copy of the 1:00 hour; a 25-hour day averages the two 1:00 hours."""
    if len(v) == 23:
        return np.insert(v, 2, v[1])
    if len(v) == 25:
        return np.concatenate([v[:1], [(v[1] + v[2]) / 2], v[3:]])
    return v


def hourly_to_days(s):
    """Series indexed by Eastern time -> (DatetimeIndex of days, array days x 24)."""
    dates, rows = [], []
    for date, day in s.groupby(s.index.date):
        v = day.to_numpy()
        if len(v) in (23, 24, 25):
            dates.append(pd.Timestamp(date)); rows.append(to_24_hours(v))
    return pd.DatetimeIndex(dates), np.vstack(rows)
