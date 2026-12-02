$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$py = 'D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe'

if (-not (Test-Path $py)) {
    throw "Python interpreter not found: $py"
}

$argsToPass = @()
if ($args.Count -eq 0) {
    $argsToPass = @('all')
} else {
    $argsToPass = @($args)
}
& $py -m src.cli.main @argsToPass
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
