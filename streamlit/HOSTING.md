# Hosting this Streamlit app for free

## 1. Streamlit Community Cloud (recommended)

1. **Push the app to GitHub**  
   Ensure this app lives in a repo (e.g. in a folder like `Kriging/streamlit/` under your repo root). The repo can be public or private (private may require approval).

2. **Go to [share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.

3. **New app**  
   - **Repository**: `your-org/your-repo`  
   - **Branch**: e.g. `main`  
   - **Main file path**: `app.py`  
   - **Root directory**: the folder that contains `app.py` and `requirements.txt`.  
     If the app is in `Kriging/streamlit/`, set:
     - **Root directory**: `Kriging/streamlit`

4. **Deploy**  
   Streamlit Cloud will run `pip install -r requirements.txt` (from the root directory above) and `streamlit run app.py`. No environment variables or secrets are required for this dummy app.

5. **Python version**  
   Use Python 3.10, 3.11, or 3.12 in the app’s runtime (set in the Cloud UI if available).

---

## 2. Other free options

- **Hugging Face Spaces**  
  Create a Space, choose “Streamlit”, put `app.py` and `requirements.txt` in the Space (or in a subfolder and set the Space to run that subfolder). The run command is `streamlit run app.py --server.port 7860`.

- **Render**  
  New “Web Service”, connect the repo, set:  
  - Build: `pip install -r requirements.txt` (use the path to this folder if needed).  
  - Start: `streamlit run app.py --server.port 10000 --server.address 0.0.0.0`.

- **Railway**  
  New project from repo, add a service that runs `streamlit run app.py`, install deps from `requirements.txt` in the same directory as `app.py`.

---

## Notes

- **Root directory**: If the repo root is not the app folder, always set “Root directory” (or equivalent) so that `requirements.txt` and `app.py` are in the same directory.
- **No API keys**: This app does not need any secrets or environment variables.
- **Python**: 3.10+ is recommended (e.g. for PyKrige and Streamlit).
