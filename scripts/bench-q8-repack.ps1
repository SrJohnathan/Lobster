param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$Lobster,
    [int]$Rounds=5
)
# Compara os três caminhos no mesmo executável e sem afinidade.
$ErrorActionPreference='Stop'
$names=@('LOBSTER_Q8_0_INTEGER','LOBSTER_Q8_0_REPACK','LOBSTER_POOL_SCHEDULE',
    'LOBSTER_POOL_SPIN_US','LOBSTER_POOL_PROFILE')
$saved=@{}
foreach ($name in $names) { $saved[$name]=[Environment]::GetEnvironmentVariable($name,'Process') }
New-Item -ItemType Directory -Force target/q8-long | Out-Null
function Invoke-BenchmarkProcess([string]$Exe, [string]$Arguments) {
    $info=[Diagnostics.ProcessStartInfo]::new()
    $info.FileName=(Resolve-Path $Exe).Path
    $info.Arguments=$Arguments
    $info.UseShellExecute=$false
    $info.CreateNoWindow=$true
    $info.RedirectStandardOutput=$true
    $info.RedirectStandardError=$true
    $proc=[Diagnostics.Process]::new()
    $proc.StartInfo=$info
    $watch=[Diagnostics.Stopwatch]::StartNew()
    [void]$proc.Start()
    [void]$proc.Handle
    $stdout=$proc.StandardOutput.ReadToEndAsync()
    $stderr=$proc.StandardError.ReadToEndAsync()
    $proc.WaitForExit()
    $watch.Stop()
    $out=$stdout.Result
    $err=$stderr.Result
    if ($proc.ExitCode -ne 0) { throw "$Exe failed: $err" }
    $cpu=$proc.TotalProcessorTime.TotalSeconds
    $proc.Dispose()
    [pscustomobject]@{stdout=$out; stderr=$err; wall_s=$watch.Elapsed.TotalSeconds; cpu_s=$cpu}
}


$results=@()
try {
    $env:LOBSTER_POOL_SCHEDULE='dynamic'
    $env:LOBSTER_POOL_SPIN_US='0'
    $env:LOBSTER_POOL_PROFILE='0'
    $quoted='"' + (Resolve-Path $Model).Path + '"'
    $modes=@('legacy','integer','repack')
    for ($round=1; $round -le $Rounds; $round++) {
        for ($offset=0; $offset -lt 3; $offset++) {
            $mode=$modes[($offset+$round-1)%3]
            $env:LOBSTER_Q8_0_INTEGER=if ($mode -eq 'legacy') {'0'} else {'1'}
            $env:LOBSTER_Q8_0_REPACK=if ($mode -eq 'repack') {'1'} else {'0'}
            $run=Invoke-BenchmarkProcess $Lobster "bench $quoted --prompt 32 --gen 128 --context 256 --threads 6"
            $fields=@{}
            foreach ($line in ($run.stdout -split "\n")) {
                if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]]=$Matches[2].Trim() }
            }
            $results+= [pscustomobject]@{round=$round; mode=$mode; decode=[double]$fields.decode_tok_s
                prefill=[double]$fields.prefill_tok_s; wall_s=$run.wall_s; cpu_s=$run.cpu_s}
            $results | ConvertTo-Json -Depth 5 | Set-Content target/q8-long/repack-model.json
            Write-Output "round=$round mode=$mode decode=$($fields.decode_tok_s) wall=$($run.wall_s)"
        }
    }
} finally {
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,$saved[$name],'Process') }
}
