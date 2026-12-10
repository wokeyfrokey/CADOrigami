@echo off
setlocal
cd /d "%~dp0"

set "BLENDER=C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"

if not exist "%BLENDER%" (
    for /d %%D in ("C:\Program Files\Blender Foundation\Blender 5.*") do (
        if exist "%%~D\blender.exe" set "BLENDER=%%~D\blender.exe"
    )
)

if not exist "%BLENDER%" (
    echo [ERROR] Blender 5.3 not found at Steam or Program Files paths.
    pause
    exit /b 1
)

echo Building CADOrigami extension with "%BLENDER%"...
"%BLENDER%" --factory-startup --command extension build

if %ERRORLEVEL% neq 0 (
    echo.
    echo [FAILED] Build exited with code %ERRORLEVEL%.
) else (
    echo.
    echo [SUCCESS] CADOrigami extension built!
)

pause
