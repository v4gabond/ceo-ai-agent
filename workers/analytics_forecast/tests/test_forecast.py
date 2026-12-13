from __future__ import annotations

import numpy as np
import pandas as pd

from app.forecast import ForecastConfig, forecast_series

# =====================================================================
# 2. Forecast Backtesting & p10/p50/p90 Interval Tests
# =====================================================================


def test_forecast_rolling_backtest_and_quantiles():
    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-09-01", periods=95, freq="D")
    trend = np.linspace(1000.0, 1450.0, len(dates))
    weekly = 120.0 * np.sin(2 * np.pi * np.arange(len(dates)) / 7.0)
    noise = rng.normal(0.0, 25.0, size=len(dates))
    y = trend + weekly + noise

    df = pd.DataFrame({
        "unique_id": ["daily_revenue"] * len(dates),
        "ds": dates,
        "y": y,
    })

    cfg = ForecastConfig(
        horizon=7,
        freq="D",
        n_windows=3,
        step_size=7,
        min_train_size=45,
        model_choice="lightgbm",
        random_state=42,
    )
    results = forecast_series(df, config=cfg)
    assert len(results) == 1

    fc = results[0]
    assert fc.unique_id == "daily_revenue"
    assert fc.selected_model == "lightgbm"
    assert len(fc.backtests) == 1
    bt = fc.backtests[0]
    assert bt["windows_evaluated"] == 3
    assert bt["mae"] >= 0.0
    assert bt["rmse"] >= bt["mae"]
    assert bt["empirical_p10_p90_coverage"] is not None
    assert 0.0 <= bt["empirical_p10_p90_coverage"] <= 100.0

    assert len(fc.forecast) == 7
    for pt in fc.forecast:
        assert pt["p10"] <= pt["p50"] <= pt["p90"]


def _series(dates: pd.DatetimeIndex, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.linspace(500.0, 800.0, len(dates)) + rng.normal(0.0, 10.0, size=len(dates))
    return pd.DataFrame({"unique_id": ["s"] * len(dates), "ds": dates, "y": y})


def test_auto_model_choice_runs_statsforecast_path():
    # "auto" is the default and used to fail because statsforecast was never fitted
    df = _series(pd.date_range("2025-01-01", periods=80, freq="D"))
    cfg = ForecastConfig(horizon=5, freq="D", n_windows=2, step_size=7, min_train_size=40)
    fc = forecast_series(df, config=cfg)[0]
    names = {b["model_name"] for b in fc.backtests}
    assert {"statsforecast_ets", "statsforecast_arima", "lightgbm"} <= names
    assert len(fc.forecast) == 5
    assert all(pd.notna(pt["p50"]) for pt in fc.forecast)


def test_statsforecast_only_without_backtest_windows():
    df = _series(pd.date_range("2025-01-01", periods=20, freq="D"))
    cfg = ForecastConfig(horizon=3, freq="D", n_windows=0, model_choice="statsforecast")
    fc = forecast_series(df, config=cfg)[0]
    assert fc.selected_model == "statsforecast_ets"
    assert len(fc.forecast) == 3


def test_weekly_series_not_on_sunday_keeps_its_data():
    # Mondays; a Sunday-anchored grid used to turn every value into NaN
    dates = pd.date_range("2024-01-01", periods=60, freq="W-MON")
    df = _series(dates)
    cfg = ForecastConfig(horizon=4, freq="W", n_windows=2, step_size=4, min_train_size=30, model_choice="lightgbm")
    fc = forecast_series(df, config=cfg)[0]
    assert fc.freq == "W"
    assert len(fc.forecast) == 4
    first = pd.Timestamp(fc.forecast[0]["ds"])
    assert first == dates[-1] + pd.Timedelta(weeks=1)
    assert first.dayofweek == 0
    assert all(pd.notna(pt["p50"]) for pt in fc.forecast)


def test_month_end_series_with_monthly_freq():
    dates = pd.date_range("2021-01-31", periods=40, freq="ME")
    df = _series(dates)
    cfg = ForecastConfig(horizon=3, freq="MS", n_windows=1, step_size=3, min_train_size=24)
    fc = forecast_series(df, config=cfg)[0]
    assert len(fc.forecast) == 3
    assert pd.Timestamp(fc.forecast[0]["ds"]).is_month_end
    assert all(pd.notna(pt["p50"]) for pt in fc.forecast)
    assert fc.backtests, "backtests should run on month-end data"

