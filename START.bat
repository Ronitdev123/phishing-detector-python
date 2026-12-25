@echo off
cd /d "%~dp0"
python -m pip install scikit-learn pandas numpy matplotlib joblib
python check.py
pause
