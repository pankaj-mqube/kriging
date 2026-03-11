"""
Plotting helpers: data map, variograms (experimental + models), kriged surfaces, ARPS curve.
Uses Plotly for a consistent, modern look.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional

# Shared layout defaults
_FONT_FAMILY = "Inter, system-ui, sans-serif"
_TITLE_FONT = dict(size=16, family=_FONT_FAMILY)
_AXIS_FONT = dict(size=12, family=_FONT_FAMILY)
_LAYOUT_COMMON = dict(
    font=dict(family=_FONT_FAMILY),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(248,249,250,1)",
    margin=dict(t=48, b=40, l=52, r=32),
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="closest",
)


def plot_data_map(df: pd.DataFrame) -> go.Figure:
    """Scatter (lat, lon) colored by qi, Di, and b — three subplots in one figure."""
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Colored by q<sub>i</sub>", "Colored by D<sub>i</sub>", "Colored by b"),
        horizontal_spacing=0.08,
    )
    lat, lon = df["lat"].values, df["lon"].values
    for col, param in enumerate(["qi", "Di", "b"], start=1):
        fig.add_trace(
            go.Scattergl(
                x=lon, y=lat,
                mode="markers",
                marker=dict(
                    size=10,
                    color=df[param].values,
                    colorscale="Viridis",
                    colorbar=dict(title=param, len=0.85, x=col / 3.0 - 0.02),
                    line=dict(width=0.5, color="white"),
                ),
                text=[f"qi={q:.2f}, Di={d:.3f}, b={b:.2f}" for q, d, b in zip(df["qi"], df["Di"], df["b"])],
                hovertemplate="lon=%{x:.4f}, lat=%{y:.4f}<br>%{text}<extra></extra>",
                showlegend=False,
            ),
            row=1, col=col,
        )
    fig.update_layout(**_LAYOUT_COMMON, height=360)
    fig.update_xaxes(title_text="Longitude", tickfont=_AXIS_FONT)
    fig.update_yaxes(title_text="Latitude", tickfont=_AXIS_FONT)
    return fig


def plot_variogram_two_models(
    variogram_data: Dict[str, Any],
    param_label: str,
    model_a: str,
    model_b: str,
) -> go.Figure:
    """
    Side-by-side comparison of two variogram models: same experimental points,
    left = model A fitted curve, right = model B fitted curve.
    """
    lags_exp = variogram_data["lags_exp"]
    gamma_exp = variogram_data["gamma_exp"]
    fitted_curves = variogram_data["fitted_curves"]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"{model_a.capitalize()}", f"{model_b.capitalize()}"),
        horizontal_spacing=0.12,
    )
    colors = {"a": "#1f77b4", "b": "#ff7f0e"}
    valid = np.isfinite(gamma_exp)
    for col, (model, key) in enumerate([(model_a, "a"), (model_b, "b")], start=1):
        fig.add_trace(
            go.Scatter(
                x=lags_exp[valid], y=gamma_exp[valid],
                mode="markers",
                name="Experimental",
                marker=dict(symbol="circle-open", size=9, line=dict(width=2, color="black")),
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
        if model in fitted_curves:
            lags_fit, gamma_fit = fitted_curves[model]
            if len(lags_fit) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=lags_fit, y=gamma_fit,
                        mode="lines",
                        name=model.capitalize(),
                        line=dict(color=colors[key], width=2),
                        showlegend=(col == 1),
                    ),
                    row=1, col=col,
                )
    fig.update_layout(
        **_LAYOUT_COMMON,
        title=dict(text=f"Compare variogram models — {param_label}", font=_TITLE_FONT),
        height=380,
    )
    fig.update_xaxes(title_text="Distance (miles)", tickfont=_AXIS_FONT)
    fig.update_yaxes(title_text="Semivariance γ(h)", tickfont=_AXIS_FONT)
    return fig


def plot_variogram(
    variogram_data: Dict[str, Any],
    param_name: str,
    param_label: str,
) -> go.Figure:
    """
    Plot experimental variogram (points) and fitted curves for each model.
    variogram_data: dict from fit_variogram_models (lags_exp, gamma_exp, fitted_curves, model_names).
    """
    lags_exp = variogram_data["lags_exp"]
    gamma_exp = variogram_data["gamma_exp"]
    fitted_curves = variogram_data["fitted_curves"]
    model_names = variogram_data.get("model_names", list(fitted_curves.keys()))

    fig = go.Figure()
    # Experimental
    valid = np.isfinite(gamma_exp)
    fig.add_trace(
        go.Scatter(
            x=lags_exp[valid],
            y=gamma_exp[valid],
            mode="markers",
            name="Experimental",
            marker=dict(symbol="circle-open", size=10, line=dict(width=2, color="black")),
            line=dict(width=0),
        )
    )
    # Fitted models (distinct colors)
    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    ]
    for i, model in enumerate(model_names):
        if model not in fitted_curves:
            continue
        lags_fit, gamma_fit = fitted_curves[model]
        if len(lags_fit) == 0:
            continue
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=lags_fit,
                y=gamma_fit,
                mode="lines",
                name=model.capitalize(),
                line=dict(color=color, width=2),
            )
        )
    fig.update_layout(
        **_LAYOUT_COMMON,
        title=dict(text=f"Variogram — {param_label}", font=_TITLE_FONT),
        xaxis_title="Distance (miles)",
        yaxis_title="Semivariance γ(h)",
        height=380,
    )
    fig.update_xaxes(tickfont=_AXIS_FONT)
    fig.update_yaxes(tickfont=_AXIS_FONT)
    return fig


def plot_kriged_surface(
    grid_lon: np.ndarray,
    grid_lat: np.ndarray,
    grid_z: np.ndarray,
    obs_lon: Optional[np.ndarray] = None,
    obs_lat: Optional[np.ndarray] = None,
    title: str = "Kriged surface",
    color_title: str = "Value",
    colorscale: str = "Viridis",
) -> go.Figure:
    """Single kriged surface (2D grid) with optional observation overlay."""
    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=grid_lon[0, :] if grid_lon.ndim > 1 else grid_lon,
            y=grid_lat[:, 0] if grid_lat.ndim > 1 else grid_lat,
            z=grid_z,
            colorscale=colorscale,
            colorbar=dict(title=color_title),
            contours=dict(showlabels=True),
        )
    )
    if obs_lon is not None and obs_lat is not None and len(obs_lon) > 0:
        fig.add_trace(
            go.Scatter(
                x=obs_lon,
                y=obs_lat,
                mode="markers",
                marker=dict(size=8, symbol="circle-open", line=dict(width=1.5, color="white")),
                name="Samples",
            )
        )
    fig.update_layout(
        **_LAYOUT_COMMON,
        title=dict(text=title, font=_TITLE_FONT),
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        height=400,
        yaxis=dict(scaleanchor="x", scaleratio=1),
    )
    fig.update_xaxes(tickfont=_AXIS_FONT)
    fig.update_yaxes(tickfont=_AXIS_FONT)
    return fig


def plot_kriged_surfaces(
    kriging_results: Dict[str, Any],
    df: pd.DataFrame,
) -> go.Figure:
    """Three kriged surfaces (qi, Di, b) as subplots."""
    grid_lat = kriging_results["grid_lat"]
    grid_lon = kriging_results["grid_lon"]
    # grid_lon can be in 0-360 from PyKrige; convert back to -180..180 for display if needed
    grid_lon_display = grid_lon.copy()
    if np.any(grid_lon_display > 180):
        grid_lon_display = np.where(grid_lon_display > 180, grid_lon_display - 360, grid_lon_display)
    obs_lon = df["lon"].values
    obs_lat = df["lat"].values

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Kriged q<sub>i</sub>", "Kriged D<sub>i</sub>", "Kriged b"),
        horizontal_spacing=0.08,
    )
    x_1d = grid_lon_display[0, :] if grid_lon_display.ndim > 1 else grid_lon_display
    y_1d = grid_lat[:, 0] if grid_lat.ndim > 1 else grid_lat
    for col, (key, label) in enumerate([("grid_qi", "q<sub>i</sub>"), ("grid_di", "D<sub>i</sub>"), ("grid_b", "b")], start=1):
        fig.add_trace(
            go.Contour(
                x=x_1d, y=y_1d, z=kriging_results[key],
                colorscale="Viridis",
                colorbar=dict(title=label, len=0.85, x=col / 3.0 - 0.02),
                contours=dict(showlabels=True),
            ),
            row=1, col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=obs_lon, y=obs_lat,
                mode="markers",
                marker=dict(size=6, symbol="circle-open", line=dict(width=1, color="white")),
                name="Samples" if col == 1 else None,
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
    fig.update_layout(**_LAYOUT_COMMON, height=400)
    fig.update_xaxes(title_text="Longitude", tickfont=_AXIS_FONT)
    fig.update_yaxes(title_text="Latitude", tickfont=_AXIS_FONT)
    return fig


def plot_kriging_variance_surfaces(
    kriging_results: Dict[str, Any],
    df: pd.DataFrame,
) -> go.Figure:
    """Three kriging variance surfaces (σ² for qi, Di, b) as subplots."""
    grid_lat = kriging_results["grid_lat"]
    grid_lon = kriging_results["grid_lon"]
    grid_lon_display = grid_lon.copy()
    if np.any(grid_lon_display > 180):
        grid_lon_display = np.where(grid_lon_display > 180, grid_lon_display - 360, grid_lon_display)
    obs_lon = df["lon"].values
    obs_lat = df["lat"].values

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Variance σ²(q<sub>i</sub>)", "Variance σ²(D<sub>i</sub>)", "Variance σ²(b)"),
        horizontal_spacing=0.08,
    )
    x_1d = grid_lon_display[0, :] if grid_lon_display.ndim > 1 else grid_lon_display
    y_1d = grid_lat[:, 0] if grid_lat.ndim > 1 else grid_lat
    for col, (key, label) in enumerate(
        [("ss_qi", "σ²(qᵢ)"), ("ss_di", "σ²(Dᵢ)"), ("ss_b", "σ²(b)")], start=1
    ):
        fig.add_trace(
            go.Contour(
                x=x_1d, y=y_1d, z=kriging_results[key],
                colorscale="Reds",
                colorbar=dict(title=label, len=0.85, x=col / 3.0 - 0.02),
                contours=dict(showlabels=True),
            ),
            row=1, col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=obs_lon, y=obs_lat,
                mode="markers",
                marker=dict(size=6, symbol="circle-open", line=dict(width=1, color="white")),
                name="Samples" if col == 1 else None,
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
    fig.update_layout(**_LAYOUT_COMMON, height=400)
    fig.update_xaxes(title_text="Longitude", tickfont=_AXIS_FONT)
    fig.update_yaxes(title_text="Latitude", tickfont=_AXIS_FONT)
    return fig


def plot_arps_curve(
    t: np.ndarray,
    q: np.ndarray,
    q_lower: Optional[np.ndarray] = None,
    q_upper: Optional[np.ndarray] = None,
    title: str = "ARPS decline curve",
) -> go.Figure:
    """Plot q(t) with optional confidence band (q_lower, q_upper)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=t, y=q, mode="lines", name="q(t)", line=dict(color="#1f77b4", width=2))
    )
    if q_lower is not None and q_upper is not None:
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([t, t[::-1]]),
                y=np.concatenate([q_upper, q_lower[::-1]]),
                fill="toself",
                fillcolor="rgba(31, 119, 180, 0.2)",
                line=dict(width=0),
                name="Uncertainty",
            )
        )
    fig.update_layout(
        **_LAYOUT_COMMON,
        title=dict(text=title, font=_TITLE_FONT),
        xaxis_title="Time (months)",
        yaxis_title="Rate q(t)",
        height=380,
    )
    fig.update_xaxes(tickfont=_AXIS_FONT)
    fig.update_yaxes(tickfont=_AXIS_FONT)
    return fig
