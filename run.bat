@echo off
REM One-click launcher (Windows). First run creates the environment and data.
cd /d %~dp0
if not exist .venv (
  echo Creating virtual environment...
  py -3.13 -m venv .venv || python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\pip install -r requirements.txt
)
if not exist data\seed_memory.db .venv\Scripts\python -m sim.make_data
.venv\Scripts\streamlit run streamlit_app.py
