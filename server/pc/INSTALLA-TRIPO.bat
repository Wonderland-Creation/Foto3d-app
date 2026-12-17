@echo off
cd /d "%~dp0"
for %%V in (3.11 3.12 3.10) do (
  py -%%V -c "" >nul 2>&1 && (py -%%V installa_tripo.py & goto fine)
)
echo Manca Python 3.11. Lo installo adesso con winget: premi un tasto per continuare, o chiudi la finestra.
pause >nul
winget install -e --id Python.Python.3.11
echo.
echo Ora chiudi questa finestra e fai di nuovo doppio clic su INSTALLA-TRIPO.bat
:fine
pause
