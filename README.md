# SANAD AI Intelligence Service

Independent FastAPI foundation for the SANAD Care monorepo. The service retains its technical name, SANAD AI Intelligence Service, and does not connect to Laravel or a database. Analytics and Gemini integration are not included in this phase.

## Requirements

- Python 3.13
- PowerShell on Windows with Python 3.13 available as `python`

## Create and activate a virtual environment

```powershell
cd python-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Install dependencies and configure

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
```

The service reads `APP_NAME`, `APP_VERSION`, `APP_ENV`, `DEBUG`, `HOST`, `PORT`, and `LOG_LEVEL` from environment variables or the local `.env` file. Defaults are suitable for local development. Do not put production secrets in this file.

## Run the service

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

- Service: <http://127.0.0.1:8001>
- Health: <http://127.0.0.1:8001/api/v1/health>
- OpenAPI docs: <http://127.0.0.1:8001/docs>

The health endpoint reports service name, status, and version. It does not inspect external dependencies or expose configuration.

## Run tests

```powershell
pytest -q
```

Tests use HTTPX with an in-process ASGI transport and need no database, Laravel process, Gemini access, or external network connection.
