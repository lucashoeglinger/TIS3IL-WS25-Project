"""Weather data download, leak-free preprocessing, and forecasting helpers.

Main entry point: :func:`fetch_data` -- downloads daily Meteostat data for a
location and returns it cleaned, gap-filled, and ready for time series modeling.
"""

from __future__ import annotations

import glob
import os
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from meteostat import Daily, Monthly, Point
from sklearn.ensemble import RandomForestRegressor

from functools import lru_cache
import logging

__all__ = [
    "WeatherPreprocessor",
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
        Forwarded to :func:`preprocess_weather` (e.g., ``train_end_date="2020-12-31"``,
        ``drop_pressure=False``, ``add_missing_flags=True``).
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
        current = chunk_end + timedelta(days=1)

    if not frames:
        raise ValueError(
            f"Meteostat returned no data for coords={tuple(coords)} "
            f"between {start_date:%Y-%m-%d} and {end_date:%Y-%m-%d}."
        )
    return pd.concat(frames)


def _prepare_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a sorted, de-duplicated, continuous daily DatetimeIndex."""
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

    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # Reindex to a strict daily calendar so missing dates become explicit NaNs
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(full_idx)
    df.index.name = "date"
    return df


def _build_doy_climatology(series: pd.Series) -> pd.Series:
    """Compute a complete 1..366 day-of-year climatology with leap-day fallback."""
    doy = series.index.dayofyear
    clim = series.groupby(doy).mean()
    # Ensure all 366 days exist (handles Feb 29 if missing in training years)
    clim = clim.reindex(range(1, 367)).interpolate(method="linear").bfill().ffill()
    return clim


class WeatherPreprocessor:
    """Leak-free time series weather imputer supporting fit/transform splits."""

    def __init__(
        self,
        drop_columns: Sequence[str] = DEFAULT_DROP_COLUMNS,
        drop_pressure: bool = True,
        min_pressure_days: int = 300,
        short_gap_limit: int = 3,
        wspd_predictors: Sequence[str] = DEFAULT_WSPD_PREDICTORS,
        n_estimators: int = 300,
        random_state: int = 42,
        n_jobs: Optional[int] = None,
        snow_gap_ranges: Optional[Iterable[Tuple[str, str]]] = None,
        add_missing_flags: bool = True,
    ) -> None:
        self.drop_columns = tuple(drop_columns)
        self.drop_pressure = drop_pressure
        self.min_pressure_days = min_pressure_days
        self.short_gap_limit = short_gap_limit
        self.wspd_predictors = tuple(wspd_predictors)
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.snow_gap_ranges = list(snow_gap_ranges) if snow_gap_ranges else None
        self.add_missing_flags = add_missing_flags

        # Learned states populated during .fit()
        self.climatologies_: Dict[str, pd.Series] = {}
        self.medians_: Dict[str, float] = {}
        self.wspd_model_: Optional[RandomForestRegressor] = None
        self.wspd_cols_: List[str] = []
        self._is_fitted: bool = False

    def _clean_base_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize index, drop unused columns, and enforce numeric types."""
        df = _prepare_index(df)
        df = df.drop(columns=[c for c in self.drop_columns if c in df.columns])
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def fit(self, data: Union[pd.DataFrame, str, Path]) -> "WeatherPreprocessor":
        """Learn climatologies, medians, and wind-speed model on training data only."""
        if isinstance(data, (str, Path)):
            data = pd.read_csv(data)

        df = self._clean_base_columns(data)

        # 1. Temperature climatologies (tmin, tmax, tavg)
        for col in ("tmin", "tmax"):
            if col in df.columns and df[col].notna().any():
                self.climatologies_[col] = _build_doy_climatology(df[col])
                self.medians_[col] = float(df[col].median())

        if "tavg" in df.columns:
            tavg_temp = df["tavg"].copy()
            if {"tmin", "tmax"} <= set(df.columns):
                tavg_temp = tavg_temp.fillna((df["tmin"] + df["tmax"]) / 2)
            if tavg_temp.notna().any():
                self.climatologies_["tavg"] = _build_doy_climatology(tavg_temp)
                self.medians_["tavg"] = float(tavg_temp.median())

        # 2. Pressure climatology (from well-covered years only)
        if "pres" in df.columns and df["pres"].notna().any():
            coverage = df["pres"].notna().groupby(df.index.year).sum()
            usable_years = coverage[coverage > self.min_pressure_days].index
            if len(usable_years) > 0:
                pres_sub = df.loc[df.index.year.isin(usable_years), "pres"]
                self.climatologies_["pres"] = _build_doy_climatology(pres_sub)
                self.medians_["pres"] = float(pres_sub.median())
            else:
                warnings.warn(
                    f"No training year has > {self.min_pressure_days} pressure rows; "
                    "using overall median fallback for 'pres'."
                )
                self.medians_["pres"] = float(df["pres"].median())

        # 3. Snow climatology
        if "snow" in df.columns and df["snow"].notna().any():
            self.climatologies_["snow"] = _build_doy_climatology(df["snow"])
            self.medians_["snow"] = float(df["snow"].median())

        # 4. Precipitation fallback (always 0.0 for missing rain)
        if "prcp" in df.columns:
            self.medians_["prcp"] = 0.0

        # 5. Train Random Forest for wind speed on clean training predictors
        if "wspd" in df.columns and df["wspd"].notna().any():
            self.wspd_cols_ = [
                c for c in self.wspd_predictors if c in df.columns and df[c].notna().any()
            ]
            if self.wspd_cols_:
                X_train = self._impute_predictors_only(df)
                known = df["wspd"].notna()
                self.wspd_model_ = RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                )
                self.wspd_model_.fit(X_train.loc[known, self.wspd_cols_], df.loc[known, "wspd"])
                self.medians_["wspd"] = float(df["wspd"].median())
            else:
                warnings.warn("No usable predictors for 'wspd'; will use median fallback.")
                self.medians_["wspd"] = float(df["wspd"].median())

        self._is_fitted = True
        return self

    def _impute_predictors_only(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic physics/climatology imputation to non-wspd columns."""
        out = df.copy()
        doy = pd.Series(out.index.dayofyear, index=out.index)

        # --- Temperature (tmin, tmax): short linear interp -> DOY climatology ---
        for col in ("tmin", "tmax"):
            if col in out.columns:
                out[col] = out[col].interpolate(
                    method="linear", limit=self.short_gap_limit, limit_area="inside"
                )
                if col in self.climatologies_:
                    out[col] = out[col].fillna(doy.map(self.climatologies_[col]))
                if col in self.medians_:
                    out[col] = out[col].fillna(self.medians_[col])

        # --- Average Temperature (tavg): exact physical formula first ---
        if "tavg" in out.columns:
            if {"tmin", "tmax"} <= set(out.columns):
                out["tavg"] = out["tavg"].fillna((out["tmin"] + out["tmax"]) / 2)
            out["tavg"] = out["tavg"].interpolate(
                method="linear", limit=self.short_gap_limit, limit_area="inside"
            )
            if "tavg" in self.climatologies_:
                out["tavg"] = out["tavg"].fillna(doy.map(self.climatologies_["tavg"]))
            if "tavg" in self.medians_:
                out["tavg"] = out["tavg"].fillna(self.medians_["tavg"])

        # --- Precipitation (prcp): fill missing days with 0.0 (never interpolate) ---
        if "prcp" in out.columns:
            out["prcp"] = out["prcp"].fillna(0.0)

        # --- Pressure (pres): short interp -> DOY climatology -> median ---
        if "pres" in out.columns:
            out["pres"] = out["pres"].interpolate(
                method="linear", limit=self.short_gap_limit, limit_area="inside"
            )
            if "pres" in self.climatologies_:
                out["pres"] = out["pres"].fillna(doy.map(self.climatologies_["pres"]))
            if "pres" in self.medians_:
                out["pres"] = out["pres"].fillna(self.medians_["pres"])

        # --- Snow depth (snow): short ffill -> DOY climatology -> 0.0 ---
        if "snow" in out.columns:
            if self.snow_gap_ranges is None:
                mask = out["snow"].isna()
            else:
                mask = pd.Series(False, index=out.index)
                for start, end in self.snow_gap_ranges:
                    mask |= (out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))

            # Short persistence forward-fill for snowpack
            ffilled = out["snow"].ffill(limit=self.short_gap_limit)
            out["snow"] = out["snow"].where(~mask, ffilled)

            # Remaining masked gaps filled with climatology
            if "snow" in self.climatologies_:
                still_missing = mask & out["snow"].isna()
                out["snow"] = out["snow"].where(~still_missing, doy.map(self.climatologies_["snow"]))

            out["snow"] = out["snow"].fillna(0.0)

        return out

    def transform(self, data: Union[pd.DataFrame, str, Path]) -> pd.DataFrame:
        """Impute missing values using parameters learned during .fit()."""
        if not self._is_fitted:
            raise RuntimeError("Call .fit() on training data before calling .transform().")

        if isinstance(data, (str, Path)):
            data = pd.read_csv(data)

        df = self._clean_base_columns(data)

        # Record missingness indicators BEFORE imputation
        missing_flags: Dict[str, pd.Series] = {}
        if self.add_missing_flags:
            for col in df.columns:
                if col == "pres" and self.drop_pressure:
                    continue
                if df[col].isna().any():
                    missing_flags[f"{col}_was_missing"] = df[col].isna().astype("int8")

        # Impute all predictor variables
        df = self._impute_predictors_only(df)

        # Impute wind speed using trained Random Forest
        if "wspd" in df.columns and df["wspd"].isna().any():
            missing_wspd = df["wspd"].isna()
            if self.wspd_model_ is not None and self.wspd_cols_:
                df.loc[missing_wspd, "wspd"] = self.wspd_model_.predict(
                    df.loc[missing_wspd, self.wspd_cols_]
                )
            elif "wspd" in self.medians_:
                df["wspd"] = df["wspd"].fillna(self.medians_["wspd"])

        # Drop pressure if configured (after it helped predict wspd)
        if self.drop_pressure and "pres" in df.columns:
            df = df.drop(columns=["pres"])

        # Attach missingness indicator flags
        if missing_flags:
            flags_df = pd.DataFrame(missing_flags, index=df.index)
            df = pd.concat([df, flags_df], axis=1)

        return df

    def fit_transform(
        self,
        data: Union[pd.DataFrame, str, Path],
        train_end_date: Optional[Union[str, pd.Timestamp]] = None,
    ) -> pd.DataFrame:
        """Fit on the training portion (up to ``train_end_date``) and transform all data."""
        if isinstance(data, (str, Path)):
            data = pd.read_csv(data)

        prepared = _prepare_index(data)
        if train_end_date is not None:
            train_slice = prepared.loc[: pd.Timestamp(train_end_date)]
            if train_slice.empty:
                raise ValueError(f"No data found on or before train_end_date={train_end_date}.")
            self.fit(train_slice)
        else:
            self.fit(prepared)

        return self.transform(prepared)


def preprocess_weather(
    data: Union[pd.DataFrame, str, Path],
    *,
    train_end_date: Optional[Union[str, pd.Timestamp]] = None,
    drop_columns: Sequence[str] = DEFAULT_DROP_COLUMNS,
    drop_pressure: bool = True,
    min_pressure_days: int = 300,
    short_gap_limit: int = 3,
    wspd_predictors: Sequence[str] = DEFAULT_WSPD_PREDICTORS,
    n_estimators: int = 300,
    random_state: int = 42,
    n_jobs: Optional[int] = None,
    snow_gap_ranges: Optional[Iterable[Tuple[str, str]]] = None,
    add_missing_flags: bool = True,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Clean and impute a daily Meteostat dataset safely for time series modeling.

    Pass ``train_end_date`` (e.g. ``"2021-12-31"``) so climatologies and the
    wind-speed Random Forest are fit strictly on training data without leaking
    future validation/test values.
    """
    processor = WeatherPreprocessor(
        drop_columns=drop_columns,
        drop_pressure=drop_pressure,
        min_pressure_days=min_pressure_days,
        short_gap_limit=short_gap_limit,
        wspd_predictors=wspd_predictors,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
        snow_gap_ranges=snow_gap_ranges,
        add_missing_flags=add_missing_flags,
    )
    df = processor.fit_transform(data, train_end_date=train_end_date)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path)

    return df

@lru_cache(maxsize=1)
def _load(path: str):
    from neuralforecast import NeuralForecast
    for name in ("pytorch_lightning", "lightning.pytorch"):
        logging.getLogger(name).setLevel(logging.ERROR)
    nf = NeuralForecast.load(path=path, allow_pickle=True)
    for m in nf.models:
        m.trainer_kwargs.update(enable_progress_bar=False, enable_model_summary=False, logger=False)
    return nf


def predict_neural(enc_length: int, model_paths: str = "../ckpt", level: Sequence[int] | None = (95,), df=None):
    """Predict future values and prediction intervals using NeuralForecast models."""
    from IPython.utils.capture import capture_output

    previous = logging.root.manager.disable
    logging.disable(logging.INFO)          # hides INFO log lines; warnings still show
    try:
        with capture_output():             # hides prints and progress bars
            nf = _load(str(model_paths))
            return nf.predict(df=df, h=enc_length, level=None if level is None else list(level))
    finally:
        logging.disable(previous)


def predict_stats(enc_length: int, path_to_pkl: str = "../pkl", alpha: float = 0.05):
    """Make predictions and calculate confidence intervals for statsmodels models."""
    import statsmodels.api as sm

    results = {}
    for path in glob.glob(os.path.join(path_to_pkl, "*.pkl")):
        name = os.path.splitext(os.path.basename(path))[0]
        model = sm.load(path)
        fc_obj = model.get_forecast(steps=enc_length)
        results[name] = (fc_obj.predicted_mean, fc_obj.conf_int(alpha=alpha))

    return results


def predict_ml(enc_length: int, path_to_pkl: str = "../pkl", level: Sequence[int] = (95,)):
    """Make predictions and calculate prediction intervals for MLForecast models."""
    from mlforecast import MLForecast

    mlf = MLForecast.load(path_to_pkl)
    return mlf.predict(h=enc_length, level=list(level))


def fit_neural(
    df: pd.DataFrame,
    h: int,
    model_path: Union[str, Path] = "../ckpt",
    input_size: int = 30,
    max_steps: int = 500,
    freq: str = "D",
    val_size: int = 0,
    level: Sequence[int] | None = (95,),
    gru_kwargs: Optional[Dict] = None,
    overwrite: bool = True,
):
    """Train a GRU model with NeuralForecast and save/add it to ``model_path``.

    Parameters
    ----------
    df
        Training DataFrame in NeuralForecast format (columns: ``unique_id``, ``ds``, ``y``).
    h
        Forecast horizon (must match existing models in ``model_path`` if adding to one).
    model_path
        Directory where the NeuralForecast checkpoint is stored.
    input_size
        Number of past time steps used by the GRU as input.
    max_steps
        Maximum number of training steps.
    freq
        Pandas frequency string (default ``"D"`` for daily).
    val_size
        Number of validation steps passed to ``nf.fit``.
    level
        Confidence interval levels for the default MQLoss (e.g., ``(95,)``).
        Pass ``None`` to use the GRU's default loss.
    gru_kwargs
        Extra keyword arguments forwarded to ``neuralforecast.models.GRU``
        (e.g., ``{"hidden_size": 128, "dropout": 0.1, "learning_rate": 1e-3}``).
    overwrite
        Passed to ``NeuralForecast.save(overwrite=...)``.
    """
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import GRU

    model_path = Path(model_path)
    kwargs = dict(gru_kwargs or {})

    if level is not None and "loss" not in kwargs:
        kwargs["loss"] = MQLoss(level=list(level))

    gru = GRU(
        h=h,
        input_size=input_size,
        max_steps=max_steps,
        **kwargs,
    )

    nf = NeuralForecast(models=[gru], freq=freq)
    nf.fit(df=df, val_size=val_size)

    if model_path.exists() and any(model_path.iterdir()):
        existing_nf = NeuralForecast.load(path=str(model_path), allow_pickle=True)
        existing_nf.models.append(gru)
        # Keep the fitted dataset/scalers synced if needed
        existing_nf.save(path=str(model_path), overwrite=overwrite, save_dataset=True)
        result_nf = existing_nf
    else:
        model_path.mkdir(parents=True, exist_ok=True)
        nf.save(path=str(model_path), overwrite=overwrite, save_dataset=True)
        result_nf = nf

    _load.cache_clear()
    return result_nf