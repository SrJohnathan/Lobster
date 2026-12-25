param([Parameter(Mandatory=$true)][string]$Model, [int]$Rounds = 3, [switch]$ProfileOnly)

# Teste sem afinidade, separado da comparação A/B com llama.cpp.
$ErrorActionPreference = 'Stop'
$oldSchedule = $env:LOBSTER_POOL_SCHEDULE
$oldSpin = $env:LOBSTER_POOL_SPIN_US
$oldProfile = $env:LOBSTER_POOL_PROFILE
$configs = @(
    @{schedule='fixed'; spin=0}, @{schedule='fixed'; spin=25},
    @{schedule='fixed'; spin=100}, @{schedule='fixed'; spin=500},
    @{schedule='dynamic'; spin=0}, @{schedule='dynamic'; spin=25},
    @{schedule='dynamic'; spin=100}, @{schedule='dynamic'; spin=500}
)
$results = @()
New-Item -ItemType Directory -Force target/pool-bench | Out-Null
try {
    $env:LOBSTER_POOL_PROFILE = '0'
    for ($round=0; !$ProfileOnly -and $round -lt $Rounds; $round++) {
        foreach ($offset in 0..7) {
            $config = $configs[($offset + 3*$round) % 8]
            $env:LOBSTER_POOL_SCHEDULE = $config.schedule
            $env:LOBSTER_POOL_SPIN_US = "$($config.spin)"
            $output = & target/release/lobster.exe bench $Model --prompt 32 --gen 16 --context 64 --threads 6
            if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
            $fields = @{}
            foreach ($line in $output) {
                if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]] = $Matches[2] }
            }
            $results += [pscustomobject]@{round=$round+1; schedule=$config.schedule; spin=$config.spin
                prefill=[double]$fields.prefill_tok_s; decode=[double]$fields.decode_tok_s}
            $results | ConvertTo-Json | Set-Content target/pool-bench/spin.json
        }
        Write-Output "spin round=$($round+1) done"
    }
    $env:LOBSTER_POOL_PROFILE = '1'
    foreach ($config in $configs) {
        $env:LOBSTER_POOL_SCHEDULE = $config.schedule
        $env:LOBSTER_POOL_SPIN_US = "$($config.spin)"
        $log = "target/pool-bench/profile-$($config.schedule)-$($config.spin).log"
        # Windows PowerShell converte stderr nativo em ErrorRecord.
        $ErrorActionPreference = 'Continue'
        & target/release/lobster.exe bench $Model --prompt 32 --gen 16 --context 64 --threads 6 2> $log | Out-Null
        $ErrorActionPreference = 'Stop'
        if ($LASTEXITCODE -ne 0) { throw 'Profile failed' }
    }
} finally {
    $env:LOBSTER_POOL_SCHEDULE = $oldSchedule
    $env:LOBSTER_POOL_SPIN_US = $oldSpin
    $env:LOBSTER_POOL_PROFILE = $oldProfile
}
