param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$LlamaBench
)

# Diagnóstico adicional com fixação externa, específico do Windows.
$ErrorActionPreference='Stop'
$parent=[Diagnostics.Process]::GetCurrentProcess()
$original=$parent.ProcessorAffinity
$results=@()
New-Item -ItemType Directory -Force target/pool-bench | Out-Null
try {
    $parent.ProcessorAffinity=[IntPtr]0x555
    foreach ($round in 1..5) {
        $lob=& powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pin-bench-lobster.ps1 -Model $Model -Round $round
        if ($LASTEXITCODE -ne 0 -or !($lob -match '^pinned=0,1,2,3,4,5$')) { throw 'Pinning failed' }
        $line=$lob | Where-Object {$_ -match '^decode_tok_s:'}
        $lobRate=[double](($line -split ':')[1].Trim())
        $ErrorActionPreference='Continue'
        $raw=& $LlamaBench -m $Model -t 6 -C 0x555 --cpu-strict 1 -ngl 0 -r 1 -ctk f32 -ctv f32 -fa off -o json -p 0 -n 16 -d 32 2> target/pool-bench/pinned-llama.log
        $ErrorActionPreference='Stop'
        if ($LASTEXITCODE -ne 0) {throw 'llama failed'}
        $tg=($raw -join "`n" | ConvertFrom-Json) | Where-Object {$_.n_gen -eq 16}
        $results += [pscustomobject]@{round=$round;lobster=$lobRate;llama=$tg.avg_ts}
        $results | ConvertTo-Json | Set-Content target/pool-bench/pinned-paired.json
        "round=$round lobster=$lobRate llama=$($tg.avg_ts)"
    }
} finally { $parent.ProcessorAffinity=$original }
