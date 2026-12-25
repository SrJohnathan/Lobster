param([Parameter(Mandatory=$true)][string]$Model, [int]$Rounds=5)

# Compara o caminho F32 e o inteiro sem afinidade.
$ErrorActionPreference='Stop'
$oldMode=$env:LOBSTER_Q8_0_INTEGER
$oldSpin=$env:LOBSTER_POOL_SPIN_US
$oldProfile=$env:LOBSTER_POOL_PROFILE
$oldSchedule=$env:LOBSTER_POOL_SCHEDULE
$configs=@()
foreach ($spin in 0,50,200,1000) {
    foreach ($mode in 0,1) { $configs+=@{spin=$spin; mode=$mode} }
}
$results=@()
New-Item -ItemType Directory -Force target/q8-int-bench | Out-Null
try {
    $env:LOBSTER_POOL_PROFILE='0'
    $env:LOBSTER_POOL_SCHEDULE='dynamic'
    for ($round=0; $round -lt $Rounds; $round++) {
        foreach ($offset in 0..7) {
            $config=$configs[($offset+3*$round)%8]
            $env:LOBSTER_Q8_0_INTEGER="$($config.mode)"
            $env:LOBSTER_POOL_SPIN_US="$($config.spin)"
            $output=& target/release/lobster.exe bench $Model --prompt 32 --gen 16 --context 64 --threads 6
            if ($LASTEXITCODE -ne 0) {throw 'Benchmark failed'}
            $fields=@{}
            foreach ($line in $output) {
                if ($line -match '^([^:]+):\s*(.*)$') {$fields[$Matches[1]]=$Matches[2]}
            }
            $results+= [pscustomobject]@{round=$round+1;mode=$config.mode;spin=$config.spin
                prefill=[double]$fields.prefill_tok_s;decode=[double]$fields.decode_tok_s}
            $results | ConvertTo-Json | Set-Content target/q8-int-bench/results.json
        }
        "round=$($round+1) done"
    }
} finally {
    $env:LOBSTER_Q8_0_INTEGER=$oldMode
    $env:LOBSTER_POOL_SPIN_US=$oldSpin
    $env:LOBSTER_POOL_PROFILE=$oldProfile
    $env:LOBSTER_POOL_SCHEDULE=$oldSchedule
}
