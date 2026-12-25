param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$LlamaBench,
    [int]$Rounds = 5,
    [switch]$Candidate
)

# Windows, executado na raiz do workspace após build release.
# A máscara 0x555 corresponde aos P-cores físicos da máquina medida.
$ErrorActionPreference = 'Stop'
$process = [System.Diagnostics.Process]::GetCurrentProcess()
$original = $process.ProcessorAffinity
$oldSchedule = $env:LOBSTER_POOL_SCHEDULE
$oldSpin = $env:LOBSTER_POOL_SPIN_US
$oldProfile = $env:LOBSTER_POOL_PROFILE
$configs = @(
    @{name='fixed4'; threads=4; schedule='fixed'; mask=0},
    @{name='fixed6'; threads=6; schedule='fixed'; mask=0},
    @{name='dynamic4'; threads=4; schedule='dynamic'; mask=0},
    @{name='dynamic6'; threads=6; schedule='dynamic'; mask=0},
    @{name='fixed6-p'; threads=6; schedule='fixed'; mask=0x555},
    @{name='dynamic6-p'; threads=6; schedule='dynamic'; mask=0x555}
)
$results = @()
New-Item -ItemType Directory -Force target/pool-bench | Out-Null
try {
    $env:LOBSTER_POOL_PROFILE = '0'
    for ($round = 0; $round -lt $Rounds; $round++) {
        foreach ($offset in 0..($configs.Count - 1)) {
            $config = $configs[($offset + $round * 2) % $configs.Count]
            if ($config.mask) { $process.ProcessorAffinity = [IntPtr]$config.mask }
            else { $process.ProcessorAffinity = $original }
            $env:LOBSTER_POOL_SCHEDULE = $config.schedule
            $env:LOBSTER_POOL_SPIN_US = if ($Candidate -and $config.schedule -eq 'dynamic') { '0' } else { '100' }
            $affinity = ('0x{0:X}' -f $process.ProcessorAffinity.ToInt64())
            $output = & target/release/lobster.exe bench $Model --prompt 32 --gen 16 --context 64 --threads $config.threads
            if ($LASTEXITCODE -ne 0) { throw 'Lobster failed' }
            $fields = @{}
            foreach ($line in $output) {
                if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]] = $Matches[2] }
            }
            $results += [pscustomobject]@{
                round=$round+1; config=$config.name; engine='Lobster'; affinity=$affinity
                prefill=[double]$fields.prefill_tok_s; decode=[double]$fields.decode_tok_s
            }
            $mask = if ($config.mask) { '0x555' } else { '0x0' }
            $strict = if ($config.mask) { '1' } else { '0' }
            $common = @('-m',$Model,'-t',"$($config.threads)",'-C',$mask,'--cpu-strict',$strict,
                '-ngl','0','-r','1','-ctk','f32','-ctv','f32','-fa','off','-o','json')
            $raw = & $LlamaBench @common -p 32 -n 0 2> target/pool-bench/llama.log
            if ($LASTEXITCODE -ne 0) { throw 'llama.cpp prefill failed' }
            $pp = ($raw -join "`n" | ConvertFrom-Json) | Where-Object { $_.n_prompt -eq 32 }
            $raw = & $LlamaBench @common -p 0 -n 16 -d 32 2> target/pool-bench/llama.log
            if ($LASTEXITCODE -ne 0) { throw 'llama.cpp decode failed' }
            $tg = ($raw -join "`n" | ConvertFrom-Json) | Where-Object { $_.n_gen -eq 16 }
            $results += [pscustomobject]@{
                round=$round+1; config=$config.name; engine='llama.cpp'; affinity=$affinity
                prefill=$pp.avg_ts; decode=$tg.avg_ts
            }
            $resultFile = if ($Candidate) { 'candidate-ab.json' } else { 'results.json' }
            $results | ConvertTo-Json | Set-Content "target/pool-bench/$resultFile"
            Write-Output "round=$($round+1) config=$($config.name) done"
        }
    }
} finally {
    $process.ProcessorAffinity = $original
    $env:LOBSTER_POOL_SCHEDULE = $oldSchedule
    $env:LOBSTER_POOL_SPIN_US = $oldSpin
    $env:LOBSTER_POOL_PROFILE = $oldProfile
}
