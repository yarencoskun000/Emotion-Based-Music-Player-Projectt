@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 4-Bolgeli TensorFlow CNN Egitimi baslatiliyor (archive/ veri seti)...
".venv\Scripts\python.exe" notebooks\train_ferplus_4q_tf.py
pause
