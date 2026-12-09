param(
    [Parameter(Mandatory)]
    [string] $Manifest
)

$ErrorActionPreference = 'Stop'
$manifestFile = Get-Item -LiteralPath $Manifest
$pins = @(Get-Content -LiteralPath $manifestFile.FullName -Raw | ConvertFrom-Json)
if ($pins.Count -eq 0) {
    throw 'Supply at least one artifact pin.'
}

foreach ($pin in $pins) {
    if ([string]::IsNullOrWhiteSpace($pin.path) -or $pin.sha256 -notmatch '^[a-fA-F0-9]{64}$') {
        throw 'Each pin needs a path and a 64-character SHA-256.'
    }
    $path = $pin.path
    if (![IO.Path]::IsPathRooted($path)) {
        $path = Join-Path $manifestFile.DirectoryName $path
    }
    $actual = Get-FileHash -LiteralPath $path -Algorithm SHA256
    if ($actual.Hash -ne $pin.sha256) {
        throw "SHA-256 mismatch for $path"
    }
    Write-Output $actual
}
