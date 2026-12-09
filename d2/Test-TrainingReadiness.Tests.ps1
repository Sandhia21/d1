$ErrorActionPreference = 'Stop'
$check = Join-Path $PSScriptRoot 'Test-TrainingReadiness.ps1'

$current = & $check
if ($current.InputsComplete -or 'training.objective' -notin $current.Missing -or
        'authorization.training_allocation' -notin $current.Missing) {
    throw 'Expected the current experiment to report missing objective and allocation.'
}
'PASS: current experiment is incomplete'

$fixture = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ("d2-test-" + [guid]::NewGuid()))
try {
    $artifact = Join-Path $fixture.FullName 'split.txt'
    Set-Content -LiteralPath $artifact -Value 'synthetic split'
    $hash = (Get-FileHash -LiteralPath $artifact).Hash
    $experiment = Join-Path $fixture.FullName 'experiment.json'
    $manifest = Join-Path $fixture.FullName 'pins.json'
    $record = @{
        experiment = 'Synthetic test'
        team_specification = @{ reference = 'fixture'; revision = '1' }
        training = @{
            implementation_revision = 'fixture'; starting_checkpoint = 'fixture'
            objective = 'fixture'; dataset_revision = 'fixture'; split_manifest_sha256 = $hash
            preprocessing = 'fixture'; hyperparameters = @{ batch = 1 }
            seed = 0; environment_lock = 'fixture'
        }
        authorization = @{ training_allocation = 'fixture' }
    }
    $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $experiment
    ConvertTo-Json -InputObject @(@{ path = 'split.txt'; sha256 = $hash }) | Set-Content -LiteralPath $manifest

    $result = & $check -Experiment $experiment -ArtifactManifest $manifest
    if (!$result.InputsComplete -or $result.VerifiedArtifactCount -ne 1) {
        throw 'Expected complete synthetic inputs and one verified artifact.'
    }
    'PASS: complete synthetic inputs with seed zero and a relative artifact path'

    Add-Content -LiteralPath $artifact -Value 'changed'
    $result = & $check -Experiment $experiment -ArtifactManifest $manifest
    if ($result.InputsComplete -or $result.Errors[0] -notlike 'SHA-256 mismatch*') {
        throw 'Expected modified input to fail hash verification.'
    }
    'PASS: modified artifact rejected'

    $record.training.split_manifest_sha256 = 'bad hash'
    $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $experiment
    $result = & $check -Experiment $experiment
    if ($result.InputsComplete -or !$result.Errors.Count -or 'ArtifactManifest' -notin $result.Missing) {
        throw 'Expected malformed hash and missing pin manifest to be reported.'
    }
    'PASS: malformed hash and missing pin manifest reported'
} finally {
    Get-ChildItem -LiteralPath $fixture.FullName -File | Remove-Item
    Remove-Item -LiteralPath $fixture.FullName
}
