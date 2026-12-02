$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
cd "C:\deep seek\qwen2.5-1.5b\webapp"
Write-Output "启动中... 浏览器打开 http://127.0.0.1:7860 （Ctrl+C 停止）"
python -m uvicorn app:app --host 127.0.0.1 --port 7860
