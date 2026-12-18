# Rebuild and publish the public beta at https://hyoseong.dev/manneko/ from this checkout.
#
#   .\deploy\manneko\deploy.ps1            build, upload new or changed images, deploy, check
#   .\deploy\manneko\deploy.ps1 -DryRun    build and show what would be uploaded; publish nothing
#
# Needs, on this PC: .venv-gpu, data/ (images and pose results), C:\twitter-likes\web (the
# head-sized WebPs from twitter-likes-sorter), deploy\manneko\r2.env, and `npx wrangler login`.
param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$env:WRANGLER_HIDE_BANNER = "true"
$root = Resolve-Path "$PSScriptRoot\..\.."
$py = Join-Path $root ".venv-gpu\Scripts\python.exe"

function Invoke-Step($name, [scriptblock]$cmd) {
    Write-Host "`n== $name" -ForegroundColor Cyan
    # Windows PowerShell turns anything a program writes to stderr (a Python or wrangler warning)
    # into an error under "Stop"; judge each step by its exit code instead.
    $ErrorActionPreference = "Continue"
    try { & $cmd 2>&1 | ForEach-Object { "$_" } } finally { $ErrorActionPreference = "Stop" }
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE); nothing after it ran." }
}

Push-Location $root
try {
    Invoke-Step "Build the public site" { & $py deploy\manneko\build.py }
    if ($DryRun) {
        Invoke-Step "Images that would be uploaded" { & $py deploy\manneko\upload_r2.py --dry-run }
        Write-Host "`nDry run: nothing uploaded or deployed. Preview locally at http://localhost:8030/manneko/ with deploy\manneko\preview.py."
        return
    }
    Invoke-Step "Upload new or changed images to R2" { & $py deploy\manneko\upload_r2.py }
    Push-Location deploy\manneko
    try { Invoke-Step "Deploy the Worker" { npx --yes wrangler@4 deploy } } finally { Pop-Location }

    Write-Host "`n== Check the live site" -ForegroundColor Cyan
    $page = Invoke-WebRequest "https://hyoseong.dev/manneko/" -UseBasicParsing
    $data = Invoke-WebRequest "https://hyoseong.dev/manneko/api/refs.json" -UseBasicParsing
    $count = ([regex]::Matches($data.Content, '"key":')).Count
    Write-Host "page $($page.StatusCode), refs.json $($data.StatusCode) with $count references"
    Write-Host "Live: https://hyoseong.dev/manneko/ (a hard refresh may be needed; the page caches for 5 minutes)"
} finally {
    Pop-Location
}
