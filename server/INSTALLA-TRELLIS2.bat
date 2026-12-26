@echo off
chcp 65001 >nul
title Foto3D - installo TRELLIS.2
cd /d "%~dp0"
if not exist strumenti\uv.exe goto :no
if not exist cache\tmp mkdir cache\tmp
set "TEMP=%~dp0cache\tmp"
set "TMP=%~dp0cache\tmp"
set "UV_CACHE_DIR=%~dp0cache\uv"
set "UV_PYTHON_INSTALL_DIR=%~dp0strumenti\python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_NO_CONFIG=1"
set "UV_HTTP_TIMEOUT=600"
set "PYTHONUTF8=1"
echo Installo TRELLIS.2 in questa cartella. Scarica circa 12 GB: puoi continuare a usare il PC.
echo Se si interrompe, rilancialo: riprende da dove era.
"motori\venv-server\Scripts\python.exe" -u pc\installa_trellis2.py
goto :fine
:no
echo Questo file va lanciato dalla cartella Foto3D-PC del server.
:fine
echo.
pause
