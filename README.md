# E-Commerce Profitability Decision-Support App

An interactive Streamlit decision-support web application for diagnosing e-commerce profitability drivers, reconciling revenue and cost waterfalls, running what-if sensitivity scenarios, and performing goal-seeking analysis.

## Python Version

Developed and verified with **Python 3.15** (compatible with Python 3.11+ for local or Streamlit Community Cloud deployment).

## Local Setup & Execution

1. Create and activate a project-specific virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Run the application locally using the virtual environment Python interpreter:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
3. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible orders CSV file via the sidebar.

## Privacy & Data Handling

- No dataset is bundled in the repository; users upload their own CSV via the browser.
- Uploaded files are processed strictly in server memory per user session (`st.session_state`) and are never written to disk, logged, or cached across sessions.

## Cloud Deployment (Streamlit Community Cloud)

1. Push `app.py`, `data_loader.py`, `analytics.py`, `scenario_engine.py`, `requirements.txt`, `.gitignore`, and `README.md` to GitHub (datasets remain excluded by `.gitignore`).
2. Connect the GitHub repository in Streamlit Community Cloud, select `app.py` as the main file, and deploy.
