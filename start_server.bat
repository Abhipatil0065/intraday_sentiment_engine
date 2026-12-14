@echo off
cd /d C:\Users\HP\.vscode\intraday_sentiment_engine
if not exist "logs" mkdir "logs"
start /B "api" .venv\Scripts\python.exe run.py --api --watchdog >> logs\engine_watchdog.log 2>&1
