@echo off
setlocal
cd /d "%~dp0.."
where uv >nul 2>nul
if errorlevel 1 (
    echo Install uv or use the pip instructions in README.md.
    pause
    exit /b 1
)
uv python find --managed-python 3.11 >nul 2>nul
if errorlevel 1 (
    uv python install 3.11
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
uv run --managed-python --no-project --python 3.11 --with-requirements requirements.txt python -m preprocessing.run_demo %*
set "demo_status=%errorlevel%"
if not "%demo_status%"=="0" echo Demo did not finish. The error is shown above.
pause
exit /b %demo_status%
