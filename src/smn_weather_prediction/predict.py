"""Weather data download, preprocessing and forecasting helpers.

Main entry point: :func:`fetch_data` -- downloads daily Meteostat data for a
location and returns it cleaned and imputed.
"""

from __future__ import annotations

import os
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import pandas as pd
from meteostat import Daily, Monthly, Point
from sklearn.ensemble import RandomForestRegressor

__all__ = [
    "fetch_data",
    "preprocess_weather",
    "predict_neural",
    "predict_stats",
    "predict_ml",
]

DEFAULT_DROP_COLUMNS = ("tsun", "wpgt", "wdir")
DEFAULT_WSPD_PREDICTORS = ("tavg", "tmin", "tmax", "pres", "prcp", "snow")
_CHUNK_DAYS = 3652  # Meteostat requests are fetched in ~10-year chunks

def fetch_data(
    coords: Sequence[float] = (15.46257643, 48.38228155),
    mode: str = "daily",
    start_date: datetime = datetime(1970, 1, 1),
    end_date: Optional[datetime] = None,
    preprocess: bool = True,
    output_path: Optional[Union[str, Path]] = None,
    **preprocess_kwargs,
) -> pd.DataFrame:
    """Download Meteostat weather data and return it preprocessed.

    Parameters
    ----------
    coords
        ``(longitude, latitude)`` of the location.
    mode
        ``"daily"`` or ``"monthly"``. Preprocessing only supports ``"daily"``;
        for ``"monthly"`` pass ``preprocess=False``.
    start_date, end_date
        Period to download. ``end_date`` defaults to today.
    preprocess
        If True (default), run :func:`preprocess_weather` on the download.
        If False, the raw data is returned.
    output_path
        If given, the returned DataFrame is written to this CSV (date index kept).
    **preprocess_kwargs
        Forwarded to :func:`preprocess_weather` (e.g. ``drop_pressure=False``,
        ``snow_gap_ranges=[...]``, ``n_estimators=100``).

    Returns
    -------
    pandas.DataFrame
        Data indexed by date.
    """
    if mode == "monthly" and preprocess:
        raise ValueError(
            "Preprocessing only supports mode='daily'; use preprocess=False for monthly data."
        )
    if preprocess_kwargs and not preprocess:
        raise TypeError(
            f"Unexpected arguments with preprocess=False: {sorted(preprocess_kwargs)}"
        )

    df = _download(coords, mode, start_date, end_date or datetime.today())

    if preprocess:
        df = preprocess_weather(df, **preprocess_kwargs)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path)

    return df


def _download(
    coords: Sequence[float], mode: str, start_date: datetime, end_date: datetime
) -> pd.DataFrame:
    """Download raw data from Meteostat in ~10-year chunks (date index kept)."""
    if mode not in ("daily", "monthly"):
        raise ValueError("Only 'daily' and 'monthly' supported")

    lon, lat = coords
    station = Point(lat, lon)
    source = Daily if mode == "daily" else Monthly

    frames = []
    current = start_date
    while current <= end_date:
        chunk_end = min(current + timedelta(days=_CHUNK_DAYS - 1), end_date)
        chunk = source(station, current, chunk_end).fetch()
        if chunk is not None and not chunk.empty:
            frames.append(chunk)
        current = chunk_end + timedelta(days=1)  # next chunk starts the day after

    if not frames:
        raise ValueError(
            f"Meteostat returned no data for coords={tuple(coords)} "
            f"between {start_date:%Y-%m-%d} and {end_date:%Y-%m-%d}."
        )
    return pd.concat(frames)

def _prepare_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a sorted, de-duplicated DatetimeIndex."""
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        for col in ("time", "date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
                df = df.set_index(col)
                break
        else:
            raise ValueError(
                "Input needs a DatetimeIndex or a 'time'/'date' column. "
                "Note: a CSV saved with index=False has lost its dates."
            )
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


def _fill_tavg(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing tavg with (tmin + tmax) / 2."""
    if {"tavg", "tmin", "tmax"} <= set(df.columns):
        df["tavg"] = pd.to_numeric(df["tavg"], errors="coerce")
        df["tavg"] = df["tavg"].fillna((df["tmin"] + df["tmax"]) / 2)
    return df


def _fill_pressure(
    df: pd.DataFrame, min_days_per_year: int = 300, smooth_window: int = 30
) -> pd.DataFrame:
    """Fill missing pressure with the day-of-year mean of well-covered years,
    then smooth with a centred rolling mean."""
    if "pres" not in df.columns or df["pres"].notna().sum() == 0:
        return df

    doy, year = df.index.dayofyear, df.index.year
    coverage = df["pres"].notna().groupby(year).sum()
    usable_years = coverage[coverage > min_days_per_year].index

    if len(usable_years) == 0:
        warnings.warn(
            f"No year has more than {min_days_per_year} pressure observations; "
            "skipping climatology imputation for 'pres'."
        )
        return df

    in_usable = year.isin(usable_years)
    clim = df.loc[in_usable, "pres"].groupby(doy[in_usable]).mean()
    filled = df["pres"].fillna(pd.Series(doy, index=df.index).map(clim))
    df["pres"] = filled.rolling(smooth_window, center=True, min_periods=1).mean()
    return df


def _fill_wspd(
    df: pd.DataFrame,
    predictors: Sequence[str],
    n_estimators: int = 300,
    random_state: int = 42,
    smooth_window: int = 3,
    n_jobs: Optional[int] = None,
) -> pd.DataFrame:
    """Fill missing wind speed with a random forest trained on other variables."""
    if "wspd" not in df.columns or df["wspd"].isna().sum() == 0:
        return df
    if df["wspd"].notna().sum() == 0:
        warnings.warn("'wspd' has no observations; cannot train imputation model.")
        return df

    cols = [c for c in predictors if c in df.columns and df[c].notna().any()]
    if not cols:
        warnings.warn("No usable predictors for 'wspd'; skipping imputation.")
        return df

    X = df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.ffill().bfill()
    X = X.fillna(X.mean())

    known = df["wspd"].notna()
    model = RandomForestRegressor(
        n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs
    )
    model.fit(X[known], df.loc[known, "wspd"])
    df.loc[~known, "wspd"] = model.predict(X[~known])

    df["wspd"] = df["wspd"].rolling(smooth_window, center=True, min_periods=1).mean()
    return df


def _fill_snow(
    df: pd.DataFrame,
    gap_ranges: Optional[Iterable[Tuple[str, str]]] = None,
    smooth_window: int = 7,
) -> pd.DataFrame:
    """Fill snow depth with the day-of-year mean of all observed days.

    If ``gap_ranges`` is given, only those (start, end) date ranges are filled
    (as in the original notebook). Otherwise every missing day is filled.
    """
    if "snow" not in df.columns or df["snow"].notna().sum() == 0:
        return df

    doy = pd.Series(df.index.dayofyear, index=df.index)
    clim = df["snow"].groupby(doy).mean()
    climatology = doy.map(clim)

    if gap_ranges is None:
        mask = df["snow"].isna()
    else:
        mask = pd.Series(False, index=df.index)
        for start, end in gap_ranges:
            mask |= (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))

    df["snow"] = df["snow"].where(~mask, climatology)
    df["snow"] = df["snow"].rolling(smooth_window, center=True, min_periods=1).mean()
    return df


def preprocess_weather(
    data: Union[pd.DataFrame, str, Path],
    *,
    drop_columns: Sequence[str] = DEFAULT_DROP_COLUMNS,
    drop_pressure: bool = True,
    min_pressure_days: int = 300,
    wspd_predictors: Sequence[str] = DEFAULT_WSPD_PREDICTORS,
    n_estimators: int = 300,
    random_state: int = 42,
    n_jobs: Optional[int] = None,
    snow_gap_ranges: Optional[Iterable[Tuple[str, str]]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Clean and impute a daily Meteostat weather dataset.

    Steps (in order):
      1. Drop sparse/empty columns (``drop_columns``).
      2. ``tavg``: fill gaps with ``(tmin + tmax) / 2``.
      3. ``pres``: fill gaps with a day-of-year climatology built from years with
         more than ``min_pressure_days`` observations, then smooth (30-day window).
      4. ``wspd``: fill gaps with a random forest trained on ``wspd_predictors``,
         then smooth (3-day window).
      5. ``snow``: fill gaps with a day-of-year climatology, then smooth (7-day window).
      6. Optionally drop ``pres`` (``drop_pressure``) -- the original analysis found
         its imputation unreliable, but it is still used as a predictor in step 4.

    Parameters
    ----------
    data
        Daily weather DataFrame (DatetimeIndex, or a 'time'/'date' column), or a
        path to a CSV containing one.
    drop_columns
        Columns to remove if present.
    drop_pressure
        Drop ``pres`` from the result after it has been used for imputation.
    min_pressure_days
        A year counts as "complete" for the pressure climatology if it has more
        than this many observations.
    wspd_predictors
        Columns used to predict missing wind speed.
    n_estimators, random_state, n_jobs
        Random forest settings.
    snow_gap_ranges
        Optional list of ``(start, end)`` date strings. If given, snow is only
        imputed inside these ranges; if ``None``, all missing days are imputed.
    output_path
        If given, the result is written to this CSV (the date index is kept).

    Returns
    -------
    pandas.DataFrame
        The cleaned dataset with a DatetimeIndex.
    """
    if isinstance(data, (str, Path)):
        data = pd.read_csv(data)

    df = _prepare_index(data)
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    df = _fill_tavg(df)
    df = _fill_pressure(df, min_days_per_year=min_pressure_days)
    df = _fill_wspd(
        df,
        predictors=wspd_predictors,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    df = _fill_snow(df, gap_ranges=snow_gap_ranges)

    if drop_pressure and "pres" in df.columns:
        df = df.drop(columns="pres")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path)

    return df


def predict_neural(enc_length, model_paths="../ckpt", level=(95,)):
    """
    Predicts future values and prediction intervals using NeuralForecast models.

    -------Params-------
    enc_length int: The number of steps to predict in the future.
    model_paths str: Path to saved NeuralForecast models.
    level sequence[int]: Confidence levels (e.g., [95] for a 95% interval).
    """
    from neuralforecast import NeuralForecast

    nf = NeuralForecast.load(path=model_paths, allow_pickle=True)
    return nf.predict(h=enc_length, level=list(level))


def predict_stats(enc_length, path_to_pkl="../pkl", alpha=0.05):
    """
    Makes predictions and calculates confidence intervals for statsmodels models.

    -----Params------
    enc_length int: The number of steps to predict into the future.
    path_to_pkl str: Path to all `.pkl` files.
    alpha float: Significance level (0.05 = 95% confidence interval).

    -----Returns-----
    results dict: Dictionary mapping model names to tuples of (forecast, conf_int).
    """
    import glob

    import statsmodels.api as sm

    results = {}
    for path in glob.glob(os.path.join(path_to_pkl, "*.pkl")):
        name = os.path.splitext(os.path.basename(path))[0]
        model = sm.load(path)

        fc_obj = model.get_forecast(steps=enc_length)
        results[name] = (fc_obj.predicted_mean, fc_obj.conf_int(alpha=alpha))

    return results


def predict_ml(enc_length, path_to_pkl="../pkl", level=(95,)):
    """
    Makes predictions and calculates prediction intervals for MLForecast models.

    -----Params------
    enc_length int: The number of steps to predict into the future.
    path_to_pkl str: Path to saved MLForecast directory.
    level sequence[int]: Confidence levels (e.g., [95] for a 95% interval).
    """
    from mlforecast import MLForecast

    mlf = MLForecast.load(path_to_pkl)
    return mlf.predict(h=enc_length, level=list(level))