@echo off
setlocal
cd /d %~dp0
call conda activate stock-strategy-prototype
set PYTHONPATH=%CD%\src
python scripts\06_run_full_pipeline.py
