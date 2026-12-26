# Windows PowerShell bootstrap script for rag-pipeline-hybrid-search
$ErrorActionPreference = "Stop"

Write-Host "==> Creating Python virtual environment (.venv)..." -ForegroundColor Cyan
python -m venv .venv
& .\.venv\Scripts\Activate.ps1

Write-Host "==> Upgrading pip & installing dependencies..." -ForegroundColor Cyan
python -m pip install --upgrade pip
pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "==> Created .env from .env.example - add your ANTHROPIC_API_KEY or OPENAI_API_KEY." -ForegroundColor Yellow
}

Write-Host "==> Running unit tests..." -ForegroundColor Cyan
pytest -q

Write-Host "`nDone! Next steps:" -ForegroundColor Green
Write-Host "  1. Start Qdrant: docker compose up -d qdrant"
Write-Host "  2. Ingest sample docs: python scripts/ingest.py --input data/sample_docs --reset"
Write-Host "  3. Start API: uvicorn src.api.app_entry:app --reload"
Write-Host "  4. Start UI: streamlit run ui/app.py"
