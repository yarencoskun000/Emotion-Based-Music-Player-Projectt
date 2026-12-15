@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Emotion-Based Music Player Web Paneli baslatiliyor...
".venv\Scripts\python.exe" -m streamlit run app.py
pause
