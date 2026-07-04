@echo off
setlocal
cd /d %~dp0
call conda activate stock-strategy-prototype
set PYTHONPATH=%CD%\src
streamlit run streamlit_app.py
