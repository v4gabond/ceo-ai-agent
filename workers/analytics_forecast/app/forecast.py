# statsforecast / LightGBM + backtest

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS

FreqType = Literal["D", "W", "MS"]
ModelChoice = Literal["auto", "statsforecast", "lightgbm"]


@dataclass
class ForecastConfig:
    horizon: int = 14
    freq: FreqType = "D"
    n_windows: int = 4
    step_size: int = 7
    min_train_size: int = 30
    model_choice: ModelChoice = "auto"
    random_state: int = 42


@dataclass
class BacktestSummary:
    model_name: str
    windows_evaluated: int
    mae: float
    rmse: float
    mape: float | None
    empirical_p10_p90_coverage: float | None


@dataclass
class ForecastResult:
    unique_id: str
    selected_model: str
    horizon: int
    freq: str
    backtests: list[dict]
    forecast: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


_WEEKDAY_CODES = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_BASE_SEASON_LENGTH = {"D": 7, "W": 52, "MS": 12}


def _resolve_series_freq(ds: pd.Series, freq: FreqType) -> tuple[pd.Series, str]:
    """Return (dates, pandas frequency) so that the dates sit exactly on the frequency grid.

    A plain "W" grid is anchored on Sundays and "MS" on the 1st, so reindexing weekly data
    recorded on Mondays, or month-end data, onto those grids would turn every value into NaN.
    Weekly data on a single weekday keeps that weekday (e.g. "W-MON"); month-end data uses "ME".
    Anything else is snapped to the period's anchor date.
    """
    ds = ds.dt.normalize()
    if freq == "D":
        return ds, "D"
    if freq == "W":
        weekdays = ds.dt.dayofweek.unique()
        if len(weekdays) == 1:
            return ds, f"W-{_WEEKDAY_CODES[int(weekdays[0])]}"
        return ds.dt.to_period("W-SUN").dt.end_time.dt.normalize(), "W-SUN"
    if freq == "MS":
        if bool((ds.dt.day == 1).all()):
            return ds, "MS"
        if bool(ds.dt.is_month_end.all()):
            return ds, "ME"
        return ds.dt.to_period("M").dt.start_time, "MS"
    raise ValueError(f"Unsupported frequency '{freq}'.")


def _prepare_series_df(df: pd.DataFrame, freq: FreqType) -> tuple[pd.DataFrame, dict[str, str]]:
    """Validate, normalize, and complete regular calendar dates per series.

    Returns the cleaned frame and the pandas frequency resolved for each unique_id.
    """
    required = {"unique_id", "ds", "y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = df.copy()
    work["unique_id"] = work["unique_id"].astype(str)
    work["ds"] = pd.to_datetime(work["ds"]).dt.tz_localize(None)
    work["y"] = pd.to_numeric(work["y"], errors="coerce")
    work = work.dropna(subset=["ds", "y"]).sort_values(["unique_id", "ds"])

    frames: list[pd.DataFrame] = []
    freq_by_uid: dict[str, str] = {}
    for uid, grp in work.groupby("unique_id", sort=False):
        grp = grp.copy()
        grp["ds"], series_freq = _resolve_series_freq(grp["ds"], freq)
        freq_by_uid[str(uid)] = series_freq
        grp = grp.drop_duplicates(subset=["ds"], keep="last").set_index("ds")
        full_idx = pd.date_range(start=grp.index.min(), end=grp.index.max(), freq=series_freq)
        reindexed = grp.reindex(full_idx)
        reindexed["unique_id"] = uid
        # Carry the last known value across small gaps so the target has no NaNs
        reindexed["y"] = reindexed["y"].ffill()
        for col in reindexed.columns:
            if col not in {"unique_id", "y"} and pd.api.types.is_numeric_dtype(reindexed[col]):
                reindexed[col] = reindexed[col].ffill()
        reindexed = reindexed.reset_index().rename(columns={"index": "ds"})
        frames.append(reindexed)

    if not frames:
        raise ValueError("No valid time-series rows remain after cleaning.")
    return pd.concat(frames, ignore_index=True), freq_by_uid


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, p10: np.ndarray | None = None, p90: np.ndarray | None = None) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(np.square(err))))

    nonzero = np.abs(y_true) > 1e-9
    mape = float(np.mean(np.abs(err[nonzero] / y_true[nonzero])) * 100.0) if np.any(nonzero) else None

    coverage = None
    if p10 is not None and p90 is not None:
        in_band = (y_true >= p10) & (y_true <= p90)
        coverage = float(np.mean(in_band) * 100.0)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4) if mape is not None else None,
        "empirical_p10_p90_coverage": round(coverage, 2) if coverage is not None else None,
    }


def _build_lgbm_features(series_df: pd.DataFrame, lags: tuple[int, ...] = (1, 7, 14, 28)) -> tuple[pd.DataFrame, list[str]]:
    """Create leak-free lag, rolling, and calendar features for a single series."""
    feat = series_df.sort_values("ds").copy()
    dt = feat["ds"].dt
    feat["dow"] = dt.dayofweek
    feat["day"] = dt.day
    feat["month"] = dt.month
    feat["is_weekend"] = (feat["dow"] >= 5).astype(int)

    shifted_y = feat["y"].shift(1)
    for lag in lags:
        col = f"lag_{lag}"
        feat[col] = feat["y"].shift(lag)

    for win in (7, 14, 30):
        feat[f"roll_mean_{win}"] = shifted_y.rolling(win, min_periods=1).mean()
        feat[f"roll_std_{win}"] = shifted_y.rolling(win, min_periods=2).std().fillna(0.0)

    feature_cols = [
        c for c in feat.columns
        if c not in {"unique_id", "ds", "y"} and pd.api.types.is_numeric_dtype(feat[c])
    ]
    return feat, feature_cols


def _fit_predict_lgbm_recursive(
    history_df: pd.DataFrame,
    horizon: int,
    freq: str,
    seed: int,
    residual_std: float | None = None,
) -> pd.DataFrame:
    """Fit LightGBM on historical rows and recursively forecast `horizon` steps."""
    feat_df, feature_cols = _build_lgbm_features(history_df)
    train_rows = feat_df.dropna(subset=feature_cols + ["y"])
    if train_rows.empty:
        raise ValueError("Insufficient history to build LightGBM lag features.")

    X_train = train_rows[feature_cols]
    y_train = train_rows["y"]

    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=5000,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    if residual_std is None:
        train_pred = model.predict(X_train)
        std_val = float(np.std(y_train.to_numpy() - train_pred, ddof=1)) if len(y_train) > 1 else 0.0
        residual_std = max(std_val, 1e-6)

    working = history_df[["unique_id", "ds", "y"]].copy().sort_values("ds")
    uid = str(working["unique_id"].iloc[-1])
    last_ds = working["ds"].iloc[-1]
    future_dates = pd.date_range(
        start=pd.date_range(start=last_ds, periods=2, freq=freq)[-1],
        periods=horizon,
        freq=freq,
    )

    out_rows: list[dict] = []
    # z-scores for two-sided 80% interval (p10 to p90): +/- 1.28155
    z80 = 1.2815515655446004

    for step_idx, f_date in enumerate(future_dates, start=1):
        new_row = pd.DataFrame([{"unique_id": uid, "ds": f_date, "y": np.nan}])
        combined = pd.concat([working, new_row], ignore_index=True)
        step_feat, _ = _build_lgbm_features(combined)
        x_next = step_feat.iloc[[-1]][feature_cols].ffill().fillna(0.0)
        p50 = float(model.predict(x_next)[0])

        # Horizon-scaled uncertainty band
        scale = np.sqrt(step_idx)
        p10 = p50 - z80 * residual_std * scale
        p90 = p50 + z80 * residual_std * scale

        out_rows.append({
            "unique_id": uid,
            "ds": f_date,
            "lgbm_p10": round(p10, 4),
            "lgbm_p50": round(p50, 4),
            "lgbm_p90": round(p90, 4),
        })

        working = pd.concat(
            [working, pd.DataFrame([{"unique_id": uid, "ds": f_date, "y": p50}])],
            ignore_index=True,
        )

    return pd.DataFrame(out_rows)


def _fit_predict_statsforecast(
    history_df: pd.DataFrame,
    horizon: int,
    freq: str,
    base_season_length: int,
) -> pd.DataFrame:
    """Fit StatsForecast AutoETS and AutoARIMA with 80% intervals (lo-80 / hi-80 -> p10 / p90)."""
    sf_input = history_df[["unique_id", "ds", "y"]].copy()
    # Seasonal models need at least two full seasons of history
    season_length = base_season_length if len(sf_input) >= 2 * base_season_length else 1
    sf = StatsForecast(
        models=[
            AutoETS(season_length=season_length),
            AutoARIMA(season_length=season_length),
        ],
        freq=freq,
        n_jobs=1,
    )
    fc = sf.forecast(df=sf_input, h=horizon, level=[80])
    if "ds" not in fc.columns:
        fc = fc.reset_index()

    rename_map = {
        "AutoETS": "ets_p50",
        "AutoETS-lo-80": "ets_p10",
        "AutoETS-hi-80": "ets_p90",
        "AutoARIMA": "arima_p50",
        "AutoARIMA-lo-80": "arima_p10",
        "AutoARIMA-hi-80": "arima_p90",
    }
    fc = fc.rename(columns={k: v for k, v in rename_map.items() if k in fc.columns})
    fc["ds"] = pd.to_datetime(fc["ds"]).dt.tz_localize(None)
    return fc


def forecast_series(df: pd.DataFrame, config: ForecastConfig | None = None) -> list[ForecastResult]:
    """Run rolling backtests and generate p10/p50/p90 forecasts per unique_id."""
    cfg = config or ForecastConfig()
    clean_df, freq_by_uid = _prepare_series_df(df, cfg.freq)
    base_season = _BASE_SEASON_LENGTH[cfg.freq]
    results: list[ForecastResult] = []

    for uid, grp in clean_df.groupby("unique_id", sort=False):
        grp = grp.sort_values("ds").reset_index(drop=True)
        series_freq = freq_by_uid[str(uid)]
        n_obs = len(grp)

        # Build expanding-window cutoff indices inside historical data
        max_cutoff = n_obs - cfg.horizon
        min_cutoff = cfg.min_train_size
        cutoffs: list[int] = []

        if max_cutoff > min_cutoff and cfg.n_windows > 0:
            raw_cutoffs = list(range(max_cutoff, min_cutoff - 1, -cfg.step_size))
            cutoffs = sorted(raw_cutoffs[: cfg.n_windows])

        candidate_preds: dict[str, list[dict]] = {
            "statsforecast_ets": [],
            "statsforecast_arima": [],
            "lightgbm": [],
        }

        for cutoff in cutoffs:
            train_slice = grp.iloc[:cutoff].copy()
            test_slice = grp.iloc[cutoff : cutoff + cfg.horizon].copy()
            if len(test_slice) < cfg.horizon:
                continue

            y_actual = test_slice["y"].to_numpy(dtype=float)

            if cfg.model_choice in {"auto", "statsforecast"}:
                sf_fc = _fit_predict_statsforecast(train_slice, len(test_slice), series_freq, base_season)
                merged_sf = test_slice[["ds"]].merge(sf_fc, on="ds", how="left")

                for idx_row, r in merged_sf.iterrows():
                    actual_val = float(y_actual[idx_row])
                    if "ets_p50" in r and pd.notna(r["ets_p50"]):
                        candidate_preds["statsforecast_ets"].append({
                            "actual": actual_val,
                            "p10": float(r["ets_p10"]),
                            "p50": float(r["ets_p50"]),
                            "p90": float(r["ets_p90"]),
                        })
                    if "arima_p50" in r and pd.notna(r["arima_p50"]):
                        candidate_preds["statsforecast_arima"].append({
                            "actual": actual_val,
                            "p10": float(r["arima_p10"]),
                            "p50": float(r["arima_p50"]),
                            "p90": float(r["arima_p90"]),
                        })

            if cfg.model_choice in {"auto", "lightgbm"}:
                lgb_fc = _fit_predict_lgbm_recursive(
                    train_slice,
                    horizon=len(test_slice),
                    freq=series_freq,
                    seed=cfg.random_state,
                )
                merged_lgb = test_slice[["ds"]].merge(lgb_fc, on="ds", how="left")
                for idx_row, r in merged_lgb.iterrows():
                    if pd.notna(r["lgbm_p50"]):
                        candidate_preds["lightgbm"].append({
                            "actual": float(y_actual[idx_row]),
                            "p10": float(r["lgbm_p10"]),
                            "p50": float(r["lgbm_p50"]),
                            "p90": float(r["lgbm_p90"]),
                        })

        backtest_summaries: list[BacktestSummary] = []
        for model_name, rows in candidate_preds.items():
            if not rows:
                continue
            y_t = np.array([x["actual"] for x in rows], dtype=float)
            y_p = np.array([x["p50"] for x in rows], dtype=float)
            p10_a = np.array([x["p10"] for x in rows], dtype=float)
            p90_a = np.array([x["p90"] for x in rows], dtype=float)
            metrics = _compute_metrics(y_t, y_p, p10_a, p90_a)
            backtest_summaries.append(
                BacktestSummary(
                    model_name=model_name,
                    windows_evaluated=len(cutoffs),
                    **metrics,
                )
            )

        # Select winning model by lowest rolling MAE (fallback if no backtest windows fit)
        if backtest_summaries:
            winner = min(backtest_summaries, key=lambda m: m.mae)
            selected_model = winner.model_name
        else:
            selected_model = "lightgbm" if cfg.model_choice == "lightgbm" else "statsforecast_ets"

        # Produce final out-of-sample forecast on full history
        if selected_model == "lightgbm":
            final_lgb = _fit_predict_lgbm_recursive(
                grp,
                horizon=cfg.horizon,
                freq=series_freq,
                seed=cfg.random_state,
            )
            forecast_rows = [
                {
                    "ds": pd.Timestamp(r["ds"]).isoformat(),
                    "p10": round(float(r["lgbm_p10"]), 4),
                    "p50": round(float(r["lgbm_p50"]), 4),
                    "p90": round(float(r["lgbm_p90"]), 4),
                }
                for _, r in final_lgb.iterrows()
            ]
        else:
            final_sf = _fit_predict_statsforecast(
                grp, horizon=cfg.horizon, freq=series_freq, base_season_length=base_season
            )
            prefix = "ets" if selected_model == "statsforecast_ets" else "arima"
            forecast_rows = [
                {
                    "ds": pd.Timestamp(r["ds"]).isoformat(),
                    "p10": round(float(r[f"{prefix}_p10"]), 4),
                    "p50": round(float(r[f"{prefix}_p50"]), 4),
                    "p90": round(float(r[f"{prefix}_p90"]), 4),
                }
                for _, r in final_sf.iterrows()
            ]

        results.append(
            ForecastResult(
                unique_id=str(uid),
                selected_model=selected_model,
                horizon=cfg.horizon,
                freq=cfg.freq,
                backtests=[asdict(b) for b in backtest_summaries],
                forecast=forecast_rows,
            )
        )

    return results
