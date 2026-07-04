@echo off
setlocal
cd /d %~dp0

echo Creating Conda environment...
call conda env create -f environment.yml
if errorlevel 1 goto :error

echo.
echo Environment created.
echo Run: conda activate stock-strategy-prototype
echo Then copy .env.example to .env and add your keys.
echo Then run: streamlit run streamlit_app.py
exit /b 0

:error
echo Setup failed. Check that Conda is installed and available in PATH.
exit /b 1
