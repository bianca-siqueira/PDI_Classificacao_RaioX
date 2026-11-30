@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto dependencias
py -3.12 --version >nul 2>&1
if not errorlevel 1 (
  py -3.12 -m venv .venv
  goto verificar
)
py -3.11 --version >nul 2>&1
if not errorlevel 1 (
  py -3.11 -m venv .venv
  goto verificar
)
echo Instale Python 3.12 ou 3.11 em https://www.python.org/downloads/
echo Depois execute novamente este arquivo. Consulte README.md para comandos manuais.
pause
exit /b 1
:verificar
if not exist ".venv\Scripts\python.exe" (
  echo Nao foi possivel criar o ambiente Python. Consulte README.md.
  pause
  exit /b 1
)
:dependencias
".venv\Scripts\python.exe" -c "import fastapi,uvicorn,cv2,PIL,numpy,multipart" >nul 2>&1
if not errorlevel 1 goto iniciar
echo Instalando dependencias da interface. Aguarde a conclusao.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo A instalacao falhou. Confira a conexao e as mensagens acima.
  pause
  exit /b 1
)
:iniciar
echo.
echo PulmoScan - abra http://127.0.0.1:8000 no navegador.
echo Mantenha esta janela aberta. Ctrl+C encerra o servidor.
echo.
".venv\Scripts\python.exe" app.py
pause
