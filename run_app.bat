@echo off
cd /d "%~dp0"
echo Starting Breast Cancer Diagnosis Classifier...
python -m streamlit run app.py --server.port 8501 --server.headless false
pause
