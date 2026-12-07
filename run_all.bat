@echo off
title Emotion Recognition App Launcher (Flask :5000 + React :3000)
echo Dang khoi dong Flask AI (:5000) va React Web (:3000)...
start "Emotion App (:5000, :3000)" cmd /k "cd /d "%~dp0" && npm run dev"
timeout /t 4 >nul
start http://localhost:3000
