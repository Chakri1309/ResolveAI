$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}
$api = Start-Process -FilePath $python -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $root -PassThru
try {
    & $python -m streamlit run (Join-Path $root "ui\streamlit_app.py") --server.port 8501
}
finally {
    if (-not $api.HasExited) {
        Stop-Process -Id $api.Id -Force
    }
}
