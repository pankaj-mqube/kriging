"""
Variogram estimation, multi-model fitting, and three Ordinary Kriging models
(one per ARPS parameter) using PyKrige with geographic (haversine) distance.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any

# Haversine: Earth radius in km and miles (all distances in app use miles)
_EARTH_RADIUS_KM = 6371.0
_EARTH_RADIUS_MILES = 3958.8
# PyKrige with coordinates_type='geographic' returns lags in degrees (great_circle_distance)
_DEGREES_TO_MILES = (np.pi / 180.0) * _EARTH_RADIUS_MILES  # ~69.09


def _lon_to_0_360(lon: np.ndarray) -> np.ndarray:
    """Convert longitude to [0, 360] for PyKrige geographic."""
    return np.where(lon < 0, lon + 360.0, lon)


def haversine_distance_miles(
    lat1: np.ndarray, lon1: np.ndarray,
    lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    """
    Pairwise haversine distance in miles. If inputs are (n,) and (m,), returns (n, m).
    """
    lat1 = np.atleast_1d(np.asarray(lat1, dtype=float))
    lon1 = np.atleast_1d(np.asarray(lon1, dtype=float))
    lat2 = np.atleast_1d(np.asarray(lat2, dtype=float))
    lon2 = np.atleast_1d(np.asarray(lon2, dtype=float))
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    # (n,) and (m,) -> (n, m)
    dlat = lat2_rad[np.newaxis, :] - lat1_rad[:, np.newaxis]
    dlon = lon2_rad[np.newaxis, :] - lon1_rad[:, np.newaxis]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1_rad[:, np.newaxis]) * np.cos(lat2_rad[np.newaxis, :]) * np.sin(dlon / 2) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    return 2 * _EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def experimental_variogram(
    lat: np.ndarray,
    lon: np.ndarray,
    z: np.ndarray,
    n_lags: int = 10,
    max_dist: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute experimental (empirical) semivariogram using haversine distances in miles.

    Returns
    -------
    lags_center : np.ndarray, shape (n_lags,)
        Center of each distance bin (miles).
    gamma : np.ndarray, shape (n_lags,)
        Mean semivariance 0.5 * (z_i - z_j)^2 in each bin.
    """
    n = len(z)
    lat = np.asarray(lat, dtype=float).ravel()
    lon = np.asarray(lon, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    if n != len(lat) or n != len(lon):
        raise ValueError("lat, lon, z must have same length")

    # Pairwise distances in miles (upper triangle, no diagonal)
    d = haversine_distance_miles(lat, lon, lat, lon)
    iu = np.triu_indices(n, k=1)
    dists = d[iu]
    semivar = 0.5 * (z[:, np.newaxis] - z[np.newaxis, :]) ** 2
    semivar = semivar[iu]

    if max_dist is None:
        max_dist = np.nanmax(dists) * 1.001

    bins = np.linspace(0, max_dist, n_lags + 1)
    lags_center = 0.5 * (bins[:-1] + bins[1:])
    gamma = np.full(n_lags, np.nan)
    for k in range(n_lags):
        mask = (dists >= bins[k]) & (dists < bins[k + 1])
        if np.any(mask):
            gamma[k] = np.nanmean(semivar[mask])
    return lags_center, gamma


# Variogram model names to show in UI and use with PyKrige
VARIOGRAM_MODELS = ["linear", "gaussian", "spherical", "exponential", "power", "hole-effect"]


def fit_variogram_models(
    lat: np.ndarray,
    lon: np.ndarray,
    z: np.ndarray,
    n_lags: int = 10,
    model_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Fit multiple variogram models to the same (lat, lon, z) and return
    experimental variogram plus fitted curves for each model.

    Uses PyKrige OrdinaryKriging with coordinates_type='geographic' so
    distances are spherical (haversine). Returns data needed for plotting.
    """
    from pykrige.ok import OrdinaryKriging

    if model_names is None:
        model_names = ["linear", "gaussian", "spherical", "exponential", "power"]

    lon_360 = _lon_to_0_360(np.asarray(lon))
    lat = np.asarray(lat).ravel()
    z = np.asarray(z).ravel()
    n = len(z)

    # Experimental variogram (haversine, miles)
    lags_exp, gamma_exp = experimental_variogram(lat, lon, z, n_lags=n_lags)

    fitted_curves = {}
    fitted_params = {}

    for model in model_names:
        try:
            ok = OrdinaryKriging(
                lon_360,
                lat,
                z,
                variogram_model=model,
                nlags=n_lags,
                weight=False,
                verbose=False,
                enable_plotting=False,
                coordinates_type="geographic",
            )
            lags_fit, gamma_fit = ok.get_variogram_points()
            # PyKrige with geographic coords returns lags in degrees; convert to miles so
            # experimental and model curves use the same unit on the plot.
            lags_fit_miles = np.asarray(lags_fit, dtype=float) * _DEGREES_TO_MILES
            fitted_curves[model] = (lags_fit_miles, np.asarray(gamma_fit))
            if hasattr(ok, "variogram_model_parameters"):
                fitted_params[model] = getattr(ok, "variogram_model_parameters", None)
            else:
                fitted_params[model] = None
        except Exception:
            fitted_curves[model] = (np.array([]), np.array([]))
            fitted_params[model] = None

    return {
        "lags_exp": lags_exp,
        "gamma_exp": gamma_exp,
        "fitted_curves": fitted_curves,
        "fitted_params": fitted_params,
        "model_names": model_names,
    }


def leave_one_out_cv(
    lat: np.ndarray,
    lon: np.ndarray,
    z: np.ndarray,
    model_names: Optional[List[str]] = None,
    n_lags: int = 10,
) -> Dict[str, float]:
    """
    Leave-one-out cross-validation: for each variogram model, fit OK on n-1 points,
    predict at the left-out point; return RMSE per model.

    Returns
    -------
    dict[str, float]
        model_name -> RMSE (root mean squared prediction error).
    """
    from pykrige.ok import OrdinaryKriging

    if model_names is None:
        model_names = ["linear", "gaussian", "spherical", "exponential", "power"]

    lat = np.asarray(lat, dtype=float).ravel()
    lon = np.asarray(lon, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    n = len(z)
    if n < 3:
        return {m: np.nan for m in model_names}

    lon_360 = _lon_to_0_360(lon)
    out = {}

    for model in model_names:
        errors_sq = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            try:
                ok = OrdinaryKriging(
                    lon_360[mask],
                    lat[mask],
                    z[mask],
                    variogram_model=model,
                    nlags=min(n_lags, max(2, np.sum(mask) // 2)),
                    weight=False,
                    verbose=False,
                    enable_plotting=False,
                    coordinates_type="geographic",
                )
                pred, _ = ok.execute("points", np.array([lon_360[i]]), np.array([lat[i]]))
                pred_val = float(pred[0])
                errors_sq.append((z[i] - pred_val) ** 2)
            except Exception:
                errors_sq.append(np.nan)
        errors_sq = np.asarray(errors_sq, dtype=float)
        finite = np.isfinite(errors_sq)
        err = np.nan if not np.any(finite) else np.nanmean(errors_sq[finite])
        out[model] = np.sqrt(err) if np.isfinite(err) else np.nan
    return out


def cross_validate_all_params(
    df: pd.DataFrame,
    model_names: Optional[List[str]] = None,
    n_lags: int = 10,
) -> Dict[str, Dict[str, float]]:
    """
    Leave-one-out RMSE per (parameter, variogram model).

    Returns
    -------
    dict[param_name, dict[model_name, rmse]]
        e.g. cv["qi"]["spherical"] = 5.2
    """
    if model_names is None:
        model_names = ["linear", "gaussian", "spherical", "exponential", "power"]
    lat = df["lat"].values
    lon = df["lon"].values
    return {
        "qi": leave_one_out_cv(lat, lon, df["qi"].values, model_names, n_lags),
        "Di": leave_one_out_cv(lat, lon, df["Di"].values, model_names, n_lags),
        "b": leave_one_out_cv(lat, lon, df["b"].values, model_names, n_lags),
    }


def run_kriging(
    df: pd.DataFrame,
    grid_lat: np.ndarray,
    grid_lon: np.ndarray,
    variogram_qi: str = "spherical",
    variogram_di: str = "spherical",
    variogram_b: str = "spherical",
    n_lags: int = 10,
) -> Dict[str, Any]:
    """
    Run three Ordinary Kriging models (qi, Di, b) on a grid with geographic coordinates.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns lat, lon, qi, Di, b.
    grid_lat : np.ndarray
        1D array of latitude values for grid (will be meshed with grid_lon).
    grid_lon : np.ndarray
        1D array of longitude values for grid.
    variogram_qi, variogram_di, variogram_b : str
        Variogram model for each parameter.
    n_lags : int
        Number of lags for variogram fitting.

    Returns
    -------
    dict with:
        grid_lat, grid_lon : 2D arrays (meshgrid)
        grid_qi, grid_di, grid_b : 2D kriged values
        ss_qi, ss_di, ss_b : 2D kriging variance
        ok_qi, ok_di, ok_b : fitted OrdinaryKriging objects (for point prediction)
    """
    from pykrige.ok import OrdinaryKriging

    lat = df["lat"].values
    lon = df["lon"].values
    lon_360 = _lon_to_0_360(lon)

    # Grid in 0-360 for PyKrige
    grid_lon_360 = _lon_to_0_360(np.asarray(grid_lon))

    def run_one(z: np.ndarray, variogram_model: str):
        try:
            ok = OrdinaryKriging(
                lon_360,
                lat,
                z,
                variogram_model=variogram_model,
                nlags=n_lags,
                weight=False,
                verbose=False,
                enable_plotting=False,
                coordinates_type="geographic",
            )
            z_grid, ss_grid = ok.execute("grid", grid_lon_360, grid_lat)
            return ok, np.asarray(z_grid), np.asarray(ss_grid)
        except ValueError as e:
            if "lower bound" in str(e).lower() and "upper bound" in str(e).lower():
                raise ValueError(
                    "Variogram fitting failed (invalid bounds). Try more sample points, "
                    "a larger domain, or a different variogram model."
                ) from e
            raise

    ok_qi, grid_qi, ss_qi = run_one(df["qi"].values, variogram_qi)
    ok_di, grid_di, ss_di = run_one(df["Di"].values, variogram_di)
    ok_b, grid_b, ss_b = run_one(df["b"].values, variogram_b)

    # Meshgrid for plotting (grid_lat, grid_lon as 2D)
    lon_2d, lat_2d = np.meshgrid(grid_lon, grid_lat)

    return {
        "grid_lat": lat_2d,
        "grid_lon": lon_2d,
        "grid_qi": grid_qi,
        "grid_di": grid_di,
        "grid_b": grid_b,
        "ss_qi": ss_qi,
        "ss_di": ss_di,
        "ss_b": ss_b,
        "ok_qi": ok_qi,
        "ok_di": ok_di,
        "ok_b": ok_b,
    }


def predict_arps_at_point(
    ok_qi,
    ok_di,
    ok_b,
    lat: float,
    lon: float,
) -> Tuple[float, float, float, float, float, float]:
    """
    Predict qi, Di, b at a single (lat, lon) and return kriging variances.

    Returns
    -------
    qi, Di, b, ss_qi, ss_di, ss_b
    """
    lon_360 = _lon_to_0_360(np.array([lon]))[0]
    z_qi, ss_qi = ok_qi.execute("points", np.array([lon_360]), np.array([lat]))
    z_di, ss_di = ok_di.execute("points", np.array([lon_360]), np.array([lat]))
    z_b, ss_b = ok_b.execute("points", np.array([lon_360]), np.array([lat]))
    return (
        float(z_qi[0]), float(z_di[0]), float(z_b[0]),
        float(ss_qi[0]), float(ss_di[0]), float(ss_b[0]),
    )


def arps_curve(t: np.ndarray, qi: float, Di: float, b: float) -> np.ndarray:
    """ARPS hyperbolic decline: q(t) = qi / (1 + b*Di*t)^(1/b)."""
    b_safe = np.clip(b, 1e-8, None)
    return qi / np.power(1.0 + b * Di * t, 1.0 / b_safe)
