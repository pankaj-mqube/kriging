"""
Dummy data generation for Kriging + ARPS demo.
Generates (lat, lon) points with spatially correlated ARPS parameters (qi, Di, b).
"""

import numpy as np
import pandas as pd
from typing import Optional


def generate_dummy_data(
    n_points: int = 35,
    lat_min: float = 29.5,
    lat_max: float = 30.5,
    lon_min: float = -98.5,
    lon_max: float = -97.5,
    noise_level: float = 0.15,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """
    Generate dummy (lat, lon) with ARPS parameters that are spatially correlated.

    Parameters
    ----------
    n_points : int
        Number of sample points.
    lat_min, lat_max, lon_min, lon_max : float
        Bounding box for the domain (degrees).
    noise_level : float
        Relative noise added to smooth spatial fields (0 = no noise).
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: lat, lon, qi, Di, b. All values in valid ARPS ranges.
    """
    if seed is not None:
        np.random.seed(seed)

    # Uniform scatter in the box
    lat = np.random.uniform(lat_min, lat_max, n_points)
    lon = np.random.uniform(lon_min, lon_max, n_points)

    # Normalize to [0, 1] so the spatial pattern is defined relative to the box
    lat_n = (lat - lat_min) / max(lat_max - lat_min, 1e-8)
    lon_n = (lon - lon_min) / max(lon_max - lon_min, 1e-8)

    # Spatially smooth base + noise (qi, Di, b). Correlation scale in miles scales with domain size.
    qi_base = 20.0 + 50.0 * (0.4 * lat_n + 0.6 * lon_n) + 10.0 * np.sin(4 * lat_n) * np.cos(3 * lon_n)
    qi = np.clip(qi_base + noise_level * qi_base * np.random.randn(n_points), 2.0, 120.0)

    di_base = 0.1 + 0.25 * (0.5 * (1 - lat_n) + 0.5 * lon_n) + 0.05 * np.cos(5 * lat_n)
    di = np.clip(di_base + noise_level * di_base * np.random.randn(n_points), 0.02, 0.6)

    b_base = 0.5 + 1.0 * (0.5 * lat_n + 0.3 * (1 - lon_n)) + 0.2 * np.sin(3 * lat_n + 2 * lon_n)
    b = np.clip(b_base + noise_level * b_base * np.random.randn(n_points), 0.1, 2.0)

    return pd.DataFrame({
        "lat": lat,
        "lon": lon,
        "qi": qi,
        "Di": di,
        "b": b,
    })
