# Run from any working directory. All downloads stay inside this checkout.
$ErrorActionPreference = 'Stop'
$projectDirectory = Join-Path $PSScriptRoot 'Project'
Set-Location -LiteralPath $projectDirectory
$uvCommand = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCommand) {
    $uvExecutable = $uvCommand.Source
} else {
    $toolDirectory = Join-Path $projectDirectory '.local-llm/tools'
    New-Item -ItemType Directory -Path $toolDirectory -Force | Out-Null
    $uvExecutable = Join-Path $toolDirectory 'uv.exe'
    if (-not (Test-Path -LiteralPath $uvExecutable)) {
        Write-Host 'Downloading the free uv Python manager...'
        $archivePath = Join-Path $toolDirectory 'uv.zip'
        Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $archivePath
        Expand-Archive -LiteralPath $archivePath -DestinationPath $toolDirectory -Force
        Remove-Item -LiteralPath $archivePath
    }
}
$env:UV_CACHE_DIR = Join-Path $projectDirectory '.uv-cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $uvExecutable run --locked python demo.py
if ($LASTEXITCODE -ne 0) { throw "The demo stopped with exit code $LASTEXITCODE." }
