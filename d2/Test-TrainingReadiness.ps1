param(
    [string] $Experiment = (Join-Path $PSScriptRoot 'experiment.json'),
    [string] $ArtifactManifest
)

$ErrorActionPreference = 'Stop'
$record = Get-Content -LiteralPath $Experiment -Raw | ConvertFrom-Json

$required = [ordered] @{
    'team_specification.reference' = $record.team_specification.reference
    'team_specification.revision' = $record.team_specification.revision
    'training.implementation_revision' = $record.training.implementation_revision
    'training.starting_checkpoint' = $record.training.starting_checkpoint
    'training.objective' = $record.training.objective
    'training.dataset_revision' = $record.training.dataset_revision
    'training.split_manifest_sha256' = $record.training.split_manifest_sha256
    'training.preprocessing' = $record.training.preprocessing
    'training.hyperparameters' = $record.training.hyperparameters
    'training.seed' = $record.training.seed
    'training.environment_lock' = $record.training.environment_lock
    'authorization.training_allocation' = $record.authorization.training_allocation
}

$missing = @(foreach ($entry in $required.GetEnumerator()) {
    if ($null -eq $entry.Value -or ($entry.Value -is [string] -and
            [string]::IsNullOrWhiteSpace($entry.Value))) {
        $entry.Key
    }
})
$errors = @()
if ($record.training.split_manifest_sha256 -and
        $record.training.split_manifest_sha256 -notmatch '^[a-fA-F0-9]{64}$') {
    $errors += 'training.split_manifest_sha256 must contain 64 hexadecimal characters.'
}

$verifiedPins = @()
if ([string]::IsNullOrWhiteSpace($ArtifactManifest)) {
    $missing = @($missing) + 'ArtifactManifest'
} else {
    try {
        $verifiedPins = @(& (Join-Path $PSScriptRoot 'Test-ArtifactPins.ps1') -Manifest $ArtifactManifest)
        if ($record.training.split_manifest_sha256 -and
                $record.training.split_manifest_sha256 -notin $verifiedPins.Hash) {
            $errors += 'No verified artifact matches training.split_manifest_sha256.'
        }
    } catch {
        $errors += $_.Exception.Message
    }
}

[pscustomobject] @{
    Experiment = $record.experiment
    InputsComplete = @($missing).Count -eq 0 -and $errors.Count -eq 0
    Missing = @($missing)
    Errors = $errors
    VerifiedArtifactCount = $verifiedPins.Count
}
