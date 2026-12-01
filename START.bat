@echo off
setlocal
cd /d "%~dp0"
title Gribabas
where node >nul 2>&1
if errorlevel 1 goto missing_node
where npm >nul 2>&1
if errorlevel 1 goto missing_node
if not exist "backend\venv\Scripts\python.exe" goto setup
if not exist "node_modules\vite\bin\vite.js" goto setup
"backend\venv\Scripts\python.exe" -c "import importlib.util; assert all(importlib.util.find_spec(m) for m in ['cv2','onnxruntime','tensorflow','fastapi','uvicorn','multipart','PIL','numpy'])" >nul 2>&1
if errorlevel 1 goto setup
if not exist "backend\KnowledgeVision\references.npz" goto setup
if not exist "backend\KnowledgeVision\references.json" goto setup
if not exist "backend\KnowledgeVision\reference_photos.json" goto setup
if not exist "backend\KnowledgeVision\verification_text.npy" goto setup
if not exist "backend\Detector\Grounding\model_quantized.onnx" goto models
if not exist "backend\KnowledgeVision\vision_model_quantized.onnx" goto models
if not exist "backend\KnowledgeVision\DINO\model_quantized.onnx" goto models

:run
set "PATH=%CD%\backend\venv\Scripts;%PATH%"
echo Starting Gribabas at http://127.0.0.1:5173
echo The browser will open automatically. Wait for the API startup message.
echo Keep this window open. Press Ctrl+C to stop both servers.
call npm run dev:full
if errorlevel 1 goto failed
exit /b 0

:models
echo Downloading missing models. An internet connection is required.
"backend\venv\Scripts\python.exe" backend\download_detector.py
if errorlevel 1 goto failed
goto run

:setup
echo Dependencies or models are missing. Restore them before starting the app.
echo Create Python environment: py -3.13 -m venv backend\venv
echo Python packages: backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
echo Models: backend\venv\Scripts\python.exe backend\download_detector.py
echo Web packages: npm ci
pause
exit /b 1

:missing_node
echo Install Node.js 22.12 or newer, then try again.
pause
exit /b 1

:failed
echo.
echo The app stopped. Check the messages above.
echo If port 5173 or 8000 is busy, close the previous Gribabas window.
pause
exit /b 1
