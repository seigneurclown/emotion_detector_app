@echo off
title Emotion Recognition App Launcher (Flask :5000 + Auth :5001 + React :3000)
echo ========================================================
echo   FACIAL EMOTION RECOGNITION ^& ANALYTICS APP (NHOM 10)
echo ========================================================
echo Dang khoi dong Flask AI (:5000), Auth (:5001) va React Web (:3000)...
start "Emotion App Servers (:5000, :5001, :3000)" cmd /k "cd /d "%~dp0" && npm run dev"

timeout /t 4 >nul
start http://localhost:3000
