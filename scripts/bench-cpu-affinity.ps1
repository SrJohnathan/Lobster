param(
    [Parameter(Mandatory=$true)][string]$Model,
    [int]$Rounds = 3
)

# Execute na raiz do workspace após compilar lobster em release.
# As máscaras abaixo correspondem à topologia observada no i5-13400F deste teste.
# Confira a topologia antes de reutilizá-las em outra máquina.
$ErrorActionPreference = 'Stop'
$process = [System.Diagnostics.Process]::GetCurrentProcess()
$original = $process.ProcessorAffinity
$configs = @(
    @{name='auto4'; mask=0; threads=4},
    @{name='p4'; mask=0x55; threads=4},
    @{name='auto6'; mask=0; threads=6},
    @{name='p6'; mask=0x555; threads=6},
    @{name='auto10'; mask=0; threads=10}
)
$results = @()
New-Item -ItemType Directory -Force target | Out-Null
try {
    for ($round = 0; $round -lt $Rounds; $round++) {
        foreach ($offset in 0..4) {
            $config = $configs[($offset + 2 * $round) % 5]
            if ($config.mask) { $process.ProcessorAffinity = [IntPtr]$config.mask }
            else { $process.ProcessorAffinity = $original }
            $output = & target\release\lobster.exe bench $Model --prompt 32 --gen 16 --context 64 --threads $config.threads
            if ($LASTEXITCODE -ne 0) { throw "Benchmark failed: $($config.name)" }
            $fields = @{}
            foreach ($line in $output) {
                if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]] = $Matches[2] }
            }
            $results += [pscustomobject]@{
                round=$round+1
                config=$config.name
                prefill=[double]$fields.prefill_tok_s
                decode=[double]$fields.decode_tok_s
                last=$fields.ultimo_token
            }
            $results | ConvertTo-Json | Set-Content target/bench-affinity.json
            Write-Output "round=$($round+1) config=$($config.name) prefill=$($fields.prefill_tok_s) decode=$($fields.decode_tok_s)"
        }
    }
} finally {
    $process.ProcessorAffinity = $original
}
