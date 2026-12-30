@echo off
chcp 65001 >nul
setlocal
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
cd /d "%~dp0..\.."

set "PYTHON_EXE=case-01\harness\.venv\Scripts\python.exe"
set "CLOUDFLARED=phase0_mic_integrity\realtime_demo\cloudflared.exe"

if not exist "%PYTHON_EXE%" (
    echo [LOI] Khong tim thay Python venv: %PYTHON_EXE%
    pause
    exit /b 1
)

if not exist "%CLOUDFLARED%" (
    echo [LOI] Khong tim thay cloudflared.exe tai: %CLOUDFLARED%
    pause
    exit /b 1
)

echo ============================================================
echo   KHOI DONG PHASE 0 ^& MIC INTEGRITY REALTIME SERVER (v2)
echo ============================================================
echo [1/2] Dang bat FastAPI server tai http://127.0.0.1:8765 ...
start "MicIntegrity-Server" "%PYTHON_EXE%" -m uvicorn server:app --app-dir phase0_mic_integrity\realtime_demo --host 127.0.0.1 --port 8765

timeout /t 4 /nobreak >nul

echo [2/2] Dang mo Cloudflare Quick Tunnel (HTTPS cong khai)...
echo       Hay copy link https://xxxx.trycloudflare.com ben duoi gui cho ban cua ban!
echo       (Bam Ctrl+C de dung tunnel)
echo ============================================================
"%CLOUDFLARED%" tunnel --url http://127.0.0.1:8765
pause
