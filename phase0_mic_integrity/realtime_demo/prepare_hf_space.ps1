# Build a self-contained folder ready to upload to Hugging Face Spaces (Free Gradio SDK)
$ErrorActionPreference = "Stop"

$DemoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $DemoDir
$OutDir = Join-Path $ProjectRoot "hf_space_bundle"

if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Path (Join-Path $OutDir "src") | Out-Null

Copy-Item (Join-Path $DemoDir "app.py") $OutDir
Copy-Item (Join-Path $DemoDir "packages.txt") $OutDir
Copy-Item (Join-Path $DemoDir "requirements.txt") $OutDir
Copy-Item (Join-Path $DemoDir "server.py") $OutDir
Copy-Item (Join-Path $DemoDir "index.html") $OutDir
Copy-Item (Join-Path $DemoDir "HF_SPACE_README.md") (Join-Path $OutDir "README.md")
Copy-Item (Join-Path $ProjectRoot "notebooks\output\mic_integrity.onnx") (Join-Path $OutDir "mic_integrity.onnx")

Copy-Item (Join-Path $ProjectRoot "src\__init__.py") (Join-Path $OutDir "src\")
Copy-Item (Join-Path $ProjectRoot "src\schema.py") (Join-Path $OutDir "src\")
Copy-Item (Join-Path $ProjectRoot "src\campp_extractor.py") (Join-Path $OutDir "src\")
Copy-Item (Join-Path $ProjectRoot "src\runtime_adapter.py") (Join-Path $OutDir "src\")

Write-Host "Ready! Free Gradio-SDK Hugging Face Space bundle created at:" -ForegroundColor Green
Write-Host "  $OutDir"
Get-ChildItem -Recurse $OutDir | Select-Object FullName, Length | Format-Table -AutoSize
