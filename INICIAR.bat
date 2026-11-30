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

py -3.13 --version >nul 2>&1
if not errorlevel 1 (
  py -3.13 -m venv .venv
  goto verificar
)

python -c "import sys,venv; sys.exit(0 if (3,11) <= sys.version_info[:2] < (3,14) else 1)" >nul 2>&1
if not errorlevel 1 (
  python -m venv .venv
  goto verificar
)

echo Instale Python 3.11, 3.12 ou 3.13 em https://www.python.org/downloads/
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
if not errorlevel 1 goto modelo

echo Instalando dependencias da interface. Aguarde a conclusao.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo A instalacao falhou. Confira a conexao e as mensagens acima.
  pause
  exit /b 1
)

:modelo
".venv\Scripts\python.exe" -c "import json,urllib.request; s=json.load(urllib.request.urlopen('http://127.0.0.1:8001/api/status',timeout=2)); assert s.get('version')=='2.1.0-enxuta' and s.get('model',{}).get('available')" >nul 2>&1
if not errorlevel 1 (
  echo PulmoScan com modelo carregado ja esta aberto em http://127.0.0.1:8001
  start "" "http://127.0.0.1:8001/#analise"
  exit /b 0
)

if not exist "models\best_model.keras" goto iniciar

".venv\Scripts\python.exe" -c "import importlib.util; assert importlib.util.find_spec('tensorflow') is not None" >nul 2>&1
if not errorlevel 1 goto iniciar

echo Instalando TensorFlow para carregar o modelo treinado.
".venv\Scripts\python.exe" -m pip install "tensorflow>=2.16,<2.22"
if errorlevel 1 (
  echo Nao foi possivel instalar TensorFlow. Confira as mensagens acima.
  pause
  exit /b 1
)

:iniciar
echo.
echo PulmoScan - abra http://127.0.0.1:8001 no navegador.
echo Mantenha esta janela aberta. Ctrl+C encerra o servidor.
echo.
".venv\Scripts\python.exe" app.py --port 8001
pause
