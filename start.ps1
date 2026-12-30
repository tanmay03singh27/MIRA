# Sets MIRA up on first use, then starts it and opens the browser.
#   powershell -ExecutionPolicy Bypass -File start.ps1
param([int]$Port = 8000, [switch]$NoBrowser)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit code $LASTEXITCODE). See the messages above." }
}

function Find-Python {
    # "py -0p" lists installed versions without failing when one is missing.
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $listed = (& py -0p) -join "`n"
        foreach ($version in "3.13", "3.12") {
            if ($listed -match [regex]::Escape($version)) { return @("py", "-$version") }
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $version = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ($version -in "3.12", "3.13") { return @("python") }
    }
    throw "Python 3.12 or 3.13 is needed: https://www.python.org/downloads/"
}

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $found = @(Find-Python)
    $options = @($found | Select-Object -Skip 1)
    Write-Host "Creating the Python environment"
    & $found[0] @options -m venv .venv
    Assert-Ok "Creating .venv"
}

# Install again only when the pinned versions change.
$stamp = ".venv\mira-installed.txt"
$wanted = (Get-FileHash requirements.txt).Hash + (Get-FileHash constraints.txt).Hash
if (-not (Test-Path $stamp) -or (Get-Content $stamp) -ne $wanted) {
    Write-Host "Installing Python packages (several minutes the first time)"
    & $python -m pip install -r requirements.txt -c constraints.txt --disable-pip-version-check -q
    Assert-Ok "Installing Python packages"
    Set-Content $stamp $wanted
}

# Build the interface when it is missing or older than its source.
$built = Get-Item frontend\dist\index.html -ErrorAction SilentlyContinue
$sources = @(Get-ChildItem frontend\src, frontend\public -Recurse -File) + @(Get-Item frontend\package-lock.json, frontend\index.html, frontend\vite.config.ts)
if (-not $built -or ($sources | Where-Object { $_.LastWriteTime -gt $built.LastWriteTime })) {
    if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { throw "Node.js 24 is needed to build the interface: https://nodejs.org/" }
    Write-Host "Building the interface"
    Push-Location frontend
    try {
        & npm.cmd ci --no-audit --no-fund
        Assert-Ok "npm ci"
        & npm.cmd run build
        Assert-Ok "npm run build"
    } finally { Pop-Location }
}

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is in use. Try: start.ps1 -Port 8080"
}

$url = "http://localhost:$Port"
Write-Host "Starting MIRA at $url (about 20 seconds). Press Ctrl+C to stop."
$opener = $null
if (-not $NoBrowser) {
    $opener = Start-Job -ArgumentList $url {
        param($url)
        foreach ($i in 1..90) {
            try { Invoke-RestMethod "$url/api/v1/health" -TimeoutSec 2 | Out-Null; Start-Process $url; break } catch { Start-Sleep 1 }
        }
    }
}
try { & $python -m uvicorn backend.app.main:app --port $Port }
finally { if ($opener) { Remove-Job $opener -Force } }
