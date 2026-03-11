# Kriging

Kriging + ARPS materials and Streamlit app. Project root: `Kriging/` (e.g. `/home/pankaj/Work/MQube/Kriging`).

## Layout

- **streamlit/** — Streamlit app (dummy data, variograms, kriging, ARPS at point). See `streamlit/README.md`.
- **.venv/** — Python 3.12 virtual environment (create and install as below).
- **.python-version** — Python version for the project (3.12).
- **kriging.pdf**, **deep-research-report.md** — Reference docs.

## Setup and run (from this directory)

**On Debian/Ubuntu**, ensure the venv module is installed:

```bash
sudo apt install python3.12-venv
```

1. **Create the venv** (if not already present):

   ```bash
   cd /path/to/Kriging
   rm -rf .venv
   python3.12 -m venv .venv
   ```

2. **Activate and install**:

   ```bash
   source .venv/bin/activate
   pip install -r streamlit/requirements.txt
   ```

3. **Run the Streamlit app**:

   ```bash
   streamlit run streamlit/app.py
   ```

   Or use the run script (creates venv and installs deps if missing):

   ```bash
   ./run_app.sh
   ```

## Deploy to Streamlit Cloud

1. **Push this project to GitHub** (e.g. as a repo or inside a repo; the app lives in `streamlit/`).
2. Open **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **New app** and set:
   - **Repository**: `your-username/your-repo`
   - **Branch**: `main` (or your default branch)
   - **Main file path**: `app.py`
   - **App root directory**: `streamlit`  
     (Cloud runs from this folder, so `app.py` and `requirements.txt` must be there)
4. Click **Deploy**. The app will install deps from `streamlit/requirements.txt` and run `streamlit run app.py`.

More options (Hugging Face, Render, Railway): see `streamlit/HOSTING.md`.

## Paths

- All paths in this project are relative to `Kriging/` (this directory). The app is self-contained under `streamlit/` and does not reference `backend` or `AlphaWells`.
