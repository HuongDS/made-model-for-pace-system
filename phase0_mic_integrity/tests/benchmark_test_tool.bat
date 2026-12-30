@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
cd /d "%~dp0..\.."

set "PYTHON_EXE=case-01\harness\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [LOI] Khong tim thay Python venv tai: %PYTHON_EXE%
    pause
    exit /b 1
)

:MENU
cls
echo ============================================================
echo   PHASE 0 ^& MIC INTEGRITY - BENCHMARK ^& AUDIO TEST TOOL
echo ============================================================
echo   [1] Test nhanh 5 kich ban + do do tre CPU (khong can file)
echo   [2] Test file ghi am that - 1 MAY (OWNER_OK / UNKNOWN_VOICE)
echo   [3] Test file ghi am that - 2 MAY ngoi gan (PEER_BLEED)
echo   [0] Thoat
echo ============================================================
set "CHOICE=0"
set /p "CHOICE=Chon chuc nang (0-3): "

if "%CHOICE%"=="1" goto RUN_SCENARIOS
if "%CHOICE%"=="2" goto RUN_REAL_1MIC
if "%CHOICE%"=="3" goto RUN_REAL_2MIC
if "%CHOICE%"=="0" exit /b 0
goto MENU

:RUN_SCENARIOS
echo.
echo [Dang chay test_scenarios.py ...]
"%PYTHON_EXE%" phase0_mic_integrity\tests\test_scenarios.py
echo.
pause
goto MENU

:RUN_REAL_1MIC
echo.
echo (Meo: Ban co the KEO-THA file .wav/.mp3 thang vao cua so nay roi bam Enter)
echo.
set /p "ENROLL_OWNER=1. File giong mau Pha 0 cua CHU MAY (SV A): "
set /p "ENROLL_PEER=2. File giong mau Pha 0 cua BAN CUNG PHONG (SV B): "
set /p "SELF_MIC=3. File ghi am luc thi tren MIC CHU MAY (SV A): "

set "ENROLL_OWNER=!ENROLL_OWNER:"=!"
set "ENROLL_PEER=!ENROLL_PEER:"=!"
set "SELF_MIC=!SELF_MIC:"=!"

echo.
echo [Dang phan tich file ghi am (1 may)...]
"%PYTHON_EXE%" phase0_mic_integrity\tests\test_real_audio.py --enroll-owner "!ENROLL_OWNER!" --enroll-peer "!ENROLL_PEER!" --self-mic "!SELF_MIC!"
echo.
pause
goto MENU

:RUN_REAL_2MIC
echo.
echo (Meo: Ban co the KEO-THA file .wav/.mp3 thang vao cua so nay roi bam Enter)
echo.
set /p "ENROLL_OWNER=1. File giong mau Pha 0 cua CHU MAY (SV A): "
set /p "ENROLL_PEER=2. File giong mau Pha 0 cua BAN CUNG PHONG (SV B): "
set /p "SELF_MIC=3. File ghi am luc thi tren MIC CHU MAY (SV A): "
set /p "PEER_MIC=4. File ghi am DONG THOI tren MIC BAN CUNG PHONG (SV B): "

set "ENROLL_OWNER=!ENROLL_OWNER:"=!"
set "ENROLL_PEER=!ENROLL_PEER:"=!"
set "SELF_MIC=!SELF_MIC:"=!"
set "PEER_MIC=!PEER_MIC:"=!"

echo.
echo [Dang phan tich file ghi am (2 may dong thoi)...]
"%PYTHON_EXE%" phase0_mic_integrity\tests\test_real_audio.py --enroll-owner "!ENROLL_OWNER!" --enroll-peer "!ENROLL_PEER!" --self-mic "!SELF_MIC!" --peer-mic "!PEER_MIC!"
echo.
pause
goto MENU
