param([Parameter(Mandatory=$true)][string]$Model, [int]$Rounds = 5)

# Compara 4 e 6 threads sem afinidade com chunks dinâmicos e park imediato.
$ErrorActionPreference = 'Stop'
$oldSchedule = $env:LOBSTER_POOL_SCHEDULE
$oldSpin = $env:LOBSTER_POOL_SPIN_US
$oldChunk = $env:LOBSTER_POOL_CHUNK
$oldProfile = $env:LOBSTER_POOL_PROFILE
$configs = @(
    @{threads=4; chunk=1}, @{threads=6; chunk=1},
    @{threads=4; chunk=8}, @{threads=6; chunk=8},
    @{threads=4; chunk=64}, @{threads=6; chunk=64}
)
$results = @()
New-Item -ItemType Directory -Force target/pool-bench | Out-Null
try {
    $env:LOBSTER_POOL_SCHEDULE = 'dynamic'
    $env:LOBSTER_POOL_SPIN_US = '0'
    $env:LOBSTER_POOL_PROFILE = '0'
    for ($round=0; $round -lt $Rounds; $round++) {
        foreach ($offset in 0..5) {
            $config = $configs[($offset + 2*$round) % 6]
            $env:LOBSTER_POOL_CHUNK = "$($config.chunk)"
            $output = & target/release/lobster.exe bench $Model --prompt 32 --gen 16 --context 64 --threads $config.threads
            if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
            $fields = @{}
            foreach ($line in $output) {
                if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]] = $Matches[2] }
            }
            $results += [pscustomobject]@{round=$round+1; threads=$config.threads; chunk=$config.chunk
                prefill=[double]$fields.prefill_tok_s; decode=[double]$fields.decode_tok_s}
            $results | ConvertTo-Json | Set-Content target/pool-bench/chunks.json
        }
        Write-Output "chunk round=$($round+1) done"
    }
} finally {
    $env:LOBSTER_POOL_SCHEDULE = $oldSchedule
    $env:LOBSTER_POOL_SPIN_US = $oldSpin
    $env:LOBSTER_POOL_CHUNK = $oldChunk
    $env:LOBSTER_POOL_PROFILE = $oldProfile
}
