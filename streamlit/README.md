# Kriging + ARPS Streamlit App

Dummy project: generate spatially correlated ARPS parameters (qᵢ, Dᵢ, b) at (lat, lon), fit variograms with multiple models (linear, gaussian, spherical, exponential, power, hole-effect), run **three separate kriging models** (one per parameter) using **haversine (geographic) distance** via PyKrige, and plot the ARPS decline curve at any point in the domain.

## Run locally

Project root is `Kriging/` (parent of `streamlit/`). A Python 3.12 venv lives at `Kriging/.venv`.

1. **Activate the venv** (from repo root or `Kriging/`):

   ```bash
   source .venv/bin/activate   # Linux/macOS
   # or: .venv\Scripts\activate  # Windows
   ```

2. **Install dependencies** (from `Kriging/` or `Kriging/streamlit/`):

   ```bash
   pip install -r streamlit/requirements.txt
   ```

3. **Start the app** (from `Kriging/` or `Kriging/streamlit/`):

   ```bash
   streamlit run streamlit/app.py
   ```
   Or from inside `streamlit/`: `streamlit run app.py`

4. Open the URL shown in the terminal (usually `http://localhost:8501`).

## Steps in the app

1. **Data** — Generate dummy (lat, lon) with qᵢ, Dᵢ, b. View table and map colored by each parameter.
2. **Variograms** — Experimental variogram + fitted theoretical models (linear, gaussian, spherical, exponential, power) for qᵢ, Dᵢ, and b.
3. **Kriging surfaces** — Interpolated qᵢ, Dᵢ, and b on a grid (three contour maps).
4. **ARPS at point** — Pick (lat, lon); get kriged (qᵢ, Dᵢ, b) and plot the ARPS curve  
   `q(t) = qᵢ / (1 + b·Dᵢ·t)^(1/b)` with optional uncertainty band.

## Tech

- **Distance**: PyKrige with `coordinates_type="geographic"` (spherical / haversine).
- **Variogram models**: linear, gaussian, spherical, exponential, power, hole-effect.
- **Kriging**: Three `OrdinaryKriging` instances (one per ARPS parameter).

For free hosting, see [HOSTING.md](HOSTING.md).
