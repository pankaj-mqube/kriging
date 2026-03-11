"""
Kriging + ARPS Streamlit App
===========================
Dummy (lat, lon, qi, Di, b) data → variograms (multiple models) → 3 kriging models → ARPS curve anywhere.
Uses haversine (geographic) distance via PyKrige.
"""

import streamlit as st
import numpy as np
import pandas as pd

from data import generate_dummy_data
from kriging_utils import (
    fit_variogram_models,
    run_kriging,
    predict_arps_at_point,
    arps_curve,
    cross_validate_all_params,
    VARIOGRAM_MODELS,
)
from plotting import (
    plot_data_map,
    plot_variogram,
    plot_variogram_two_models,
    plot_kriged_surfaces,
    plot_kriging_variance_surfaces,
    plot_arps_curve,
)

# Page config
st.set_page_config(
    page_title="Kriging + ARPS",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a cleaner UI
st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
    h1 { font-weight: 600; color: #1e3a5f; margin-bottom: 0.5rem; }
    h2 { font-weight: 600; color: #2c5282; margin-top: 1.5rem; margin-bottom: 0.75rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { padding: 10px 20px; border-radius: 8px; }
    div[data-testid="stMetricValue"] { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar
st.sidebar.title("Settings")
st.sidebar.markdown("---")

n_points = st.sidebar.slider("Number of sample points", 15, 60, 35, 5)
seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)
noise_level = st.sidebar.slider("Noise level (spatial correlation)", 0.05, 0.35, 0.15, 0.05)

st.sidebar.markdown("**Domain**")
col_a, col_b = st.sidebar.columns(2)
with col_a:
    lat_min = st.number_input("Lat min", value=29.5, format="%.2f", key="lat_min")
    lon_min = st.number_input("Lon min", value=-98.5, format="%.2f", key="lon_min")
with col_b:
    lat_max = st.number_input("Lat max", value=30.5, format="%.2f", key="lat_max")
    lon_max = st.number_input("Lon max", value=-97.5, format="%.2f", key="lon_max")

st.sidebar.markdown("---")
st.sidebar.markdown("**Variogram / Kriging**")
n_lags = st.sidebar.slider("Variogram lags", 6, 20, 10, 1)
variogram_qi = st.sidebar.selectbox("Variogram for qᵢ", VARIOGRAM_MODELS, index=2)
variogram_di = st.sidebar.selectbox("Variogram for Dᵢ", VARIOGRAM_MODELS, index=2)
variogram_b = st.sidebar.selectbox("Variogram for b", VARIOGRAM_MODELS, index=2)

grid_res = st.sidebar.slider("Grid resolution (points per axis)", 15, 50, 30, 5)

# Generate data from current sidebar params (no cache so domain/points changes take effect)
def get_data(n_points, lat_min, lat_max, lon_min, lon_max, noise_level, seed):
    return generate_dummy_data(
        n_points=n_points,
        lat_min=float(lat_min),
        lat_max=float(lat_max),
        lon_min=float(lon_min),
        lon_max=float(lon_max),
        noise_level=noise_level,
        seed=seed,
    )

df = get_data(n_points, lat_min, lat_max, lon_min, lon_max, noise_level, seed)

# Main
st.title("Kriging + ARPS decline curves")
st.markdown(
    "Dummy spatially correlated ARPS parameters (qᵢ, Dᵢ, b) → variogram fitting → "
    "three kriging models (haversine distance) → predict ARPS anywhere."
)
st.markdown("---")

tabs = st.tabs(["1. Data", "2. Variograms", "3. Kriging surfaces", "4. ARPS at point"])

# Tab 1: Data
with tabs[0]:
    st.subheader("Sample data and map")
    st.dataframe(df.style.format({"lat": "{:.4f}", "lon": "{:.4f}", "qi": "{:.2f}", "Di": "{:.3f}", "b": "{:.2f}"}), width="stretch", height=220)
    fig_map = plot_data_map(df)
    st.plotly_chart(fig_map, width="stretch")

# Tab 2: Variograms
with tabs[1]:
    st.subheader("Variogram models (experimental + fitted)")
    st.markdown("Semivariance vs distance (miles). Multiple theoretical models fitted for each parameter.")
    st.caption(
        "The synthetic field is defined on *normalized* coordinates (same pattern in the 0–1 box), so the variogram *shape* can look similar when you change domain or points: **larger domain** mainly stretches the distance axis (miles); **more points** give a denser scatter but similar structure. Try a much larger domain (e.g. 2°×2°) or a different **random seed** to see clearer changes."
    )

    n_lags_var = n_lags
    vario_qi = fit_variogram_models(df["lat"].values, df["lon"].values, df["qi"].values, n_lags=n_lags_var)
    vario_di = fit_variogram_models(df["lat"].values, df["lon"].values, df["Di"].values, n_lags=n_lags_var)
    vario_b = fit_variogram_models(df["lat"].values, df["lon"].values, df["b"].values, n_lags=n_lags_var)

    # Leave-one-out cross-validation: RMSE per variogram model
    st.markdown("**Leave-one-out cross-validation (RMSE)** — lower is better; use this to choose a variogram model.")
    with st.spinner("Computing leave-one-out CV..."):
        cv_results = cross_validate_all_params(df, model_names=VARIOGRAM_MODELS, n_lags=n_lags_var)
    cv_df = pd.DataFrame({
        "qᵢ RMSE": [cv_results["qi"].get(m, np.nan) for m in VARIOGRAM_MODELS],
        "Dᵢ RMSE": [cv_results["Di"].get(m, np.nan) for m in VARIOGRAM_MODELS],
        "b RMSE": [cv_results["b"].get(m, np.nan) for m in VARIOGRAM_MODELS],
    }, index=[m.capitalize() for m in VARIOGRAM_MODELS])
    best_qi = min(cv_results["qi"], key=cv_results["qi"].get)
    best_di = min(cv_results["Di"], key=cv_results["Di"].get)
    best_b = min(cv_results["b"], key=cv_results["b"].get)
    st.dataframe(
        cv_df.style.format("{:.4f}").highlight_min(axis=0, subset=cv_df.columns, color="rgba(144, 238, 144, 0.4)"),
        width="stretch",
        height=(len(VARIOGRAM_MODELS) * 32 + 38),
    )
    st.caption(f"Best by RMSE: qᵢ → {best_qi}, Dᵢ → {best_di}, b → {best_b}")

    # Small multiple: compare two variogram models side-by-side
    st.markdown("**Compare two variogram models**")
    comp_param = st.selectbox("Parameter", ["qᵢ", "Dᵢ", "b"], key="comp_param")
    param_key = {"qᵢ": "qi", "Dᵢ": "Di", "b": "b"}[comp_param]
    vario_map = {"qᵢ": vario_qi, "Dᵢ": vario_di, "b": vario_b}
    comp_vario = vario_map[comp_param]
    model_options = [m.capitalize() for m in VARIOGRAM_MODELS]
    c1, c2 = st.columns(2)
    with c1:
        model_a = st.selectbox("Model A", model_options, index=2, key="model_a")
    with c2:
        model_b = st.selectbox("Model B", model_options, index=3, key="model_b")
    model_a_key = model_a.lower()
    model_b_key = model_b.lower()
    if model_a_key != model_b_key:
        fig_comp = plot_variogram_two_models(comp_vario, comp_param, model_a_key, model_b_key)
        st.plotly_chart(fig_comp, width="stretch")
    else:
        st.info("Select two different models to compare.")

    st.markdown("---")
    st.markdown("**All variogram fits**")
    v1, v2, v3 = st.columns(3)
    with v1:
        st.plotly_chart(plot_variogram(vario_qi, "qi", "qᵢ"), width="stretch")
    with v2:
        st.plotly_chart(plot_variogram(vario_di, "Di", "Dᵢ"), width="stretch")
    with v3:
        st.plotly_chart(plot_variogram(vario_b, "b", "b"), width="stretch")

# Tab 3: Kriging
with tabs[2]:
    st.subheader("Kriged surfaces")
    grid_lat_1d = np.linspace(lat_min, lat_max, grid_res)
    grid_lon_1d = np.linspace(lon_min, lon_max, grid_res)
    try:
        kriging_results = run_kriging(
            df,
            grid_lat_1d,
            grid_lon_1d,
            variogram_qi=variogram_qi,
            variogram_di=variogram_di,
            variogram_b=variogram_b,
            n_lags=n_lags,
        )
        fig_surf = plot_kriged_surfaces(kriging_results, df)
        st.plotly_chart(fig_surf, width="stretch")
        st.subheader("Kriging variance (uncertainty)")
        st.caption("Prediction variance σ² from ordinary kriging; higher values indicate more uncertainty.")
        fig_var = plot_kriging_variance_surfaces(kriging_results, df)
        st.plotly_chart(fig_var, width="stretch")
        st.session_state["kriging_results"] = kriging_results
    except Exception as e:
        msg = (
            "Variogram fitting failed (invalid bounds). Try more sample points, "
            "a larger domain, or a different variogram model."
            if "lower bound" in str(e).lower() and "upper bound" in str(e).lower()
            else str(e)
        )
        st.error(msg)
        st.session_state["kriging_results"] = None

# Tab 4: ARPS at point
with tabs[3]:
    st.subheader("ARPS decline curve at a point")
    st.markdown("Choose (lat, lon); kriged (qᵢ, Dᵢ, b) are used to plot q(t) = qᵢ / (1 + b·Dᵢ·t)^(1/b).")
    if "kriging_results" not in st.session_state or st.session_state["kriging_results"] is None:
        grid_lat_1d = np.linspace(lat_min, lat_max, grid_res)
        grid_lon_1d = np.linspace(lon_min, lon_max, grid_res)
        try:
            st.session_state["kriging_results"] = run_kriging(
                df, grid_lat_1d, grid_lon_1d,
                variogram_qi=variogram_qi, variogram_di=variogram_di, variogram_b=variogram_b,
                n_lags=n_lags,
            )
        except Exception as e:
            msg = (
                "Variogram fitting failed (invalid bounds). Try more sample points, "
                "a larger domain, or a different variogram model."
                if "lower bound" in str(e).lower() and "upper bound" in str(e).lower()
                else str(e)
            )
            st.error(msg)
            st.stop()
    kr = st.session_state["kriging_results"]
    c1, c2 = st.columns([1, 1])
    with c1:
        pred_lat = st.number_input("Latitude", value=float(np.median(df["lat"])), format="%.4f", key="pred_lat")
    with c2:
        pred_lon = st.number_input("Longitude", value=float(np.median(df["lon"])), format="%.4f", key="pred_lon")

    qi_p, di_p, b_p, ss_qi, ss_di, ss_b = predict_arps_at_point(kr["ok_qi"], kr["ok_di"], kr["ok_b"], pred_lat, pred_lon)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Kriged qᵢ", f"{qi_p:.2f}")
    with m2:
        st.metric("Kriged Dᵢ", f"{di_p:.4f}")
    with m3:
        st.metric("Kriged b", f"{b_p:.3f}")

    t = np.linspace(0, 360, 200)
    q = arps_curve(t, qi_p, di_p, b_p)
    # Optional uncertainty band from kriging variance (approximate: scale by sqrt(ss) on params)
    q_upper = arps_curve(t, qi_p + 2 * np.sqrt(ss_qi), np.clip(di_p - 2 * np.sqrt(ss_di), 1e-6, None), np.clip(b_p + 2 * np.sqrt(ss_b), 0.1, None))
    q_lower = arps_curve(t, np.maximum(qi_p - 2 * np.sqrt(ss_qi), 0.1), di_p + 2 * np.sqrt(ss_di), np.clip(b_p - 2 * np.sqrt(ss_b), 0.1, None))
    fig_arps = plot_arps_curve(t, q, q_lower, q_upper, title=f"ARPS at ({pred_lat:.4f}, {pred_lon:.4f})")
    st.plotly_chart(fig_arps, width="stretch")

st.sidebar.markdown("---")
st.sidebar.caption("Kriging uses PyKrige with coordinates_type='geographic' (haversine).")
