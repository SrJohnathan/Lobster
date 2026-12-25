param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$Lobster,
    [int]$Rounds=3,
    [switch]$NoProfile
)
# Perfil do pool em processos independentes, sem afinidade.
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
    $env:LOBSTER_Q8_0_INTEGER='0'
    $env:LOBSTER_Q8_0_REPACK='0'
    $env:LOBSTER_POOL_SPIN_US='0'
    $env:LOBSTER_POOL_PROFILE=if ($NoProfile) {'0'} else {'1'}
    $quoted='"' + (Resolve-Path $Model).Path + '"'
    $modes=@('fixed-4','fixed-6','dynamic-4','dynamic-6')
    for ($round=1; $round -le $Rounds; $round++) {
        for ($offset=0; $offset -lt $modes.Length; $offset++) {
            $mode=$modes[($offset+$round-1)%$modes.Length]
            $schedule,$threads=$mode -split '-'
            $env:LOBSTER_POOL_SCHEDULE=$schedule
            $run=Invoke-BenchmarkProcess $Lobster "bench $quoted --prompt 32 --gen 128 --context 256 --threads $threads"
            $fields=@{}
            foreach ($line in ($run.stdout -split "\n")) {
                if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]]=$Matches[2].Trim() }
            }
            $workers=@()
            foreach ($line in ($run.stderr -split "\n")) {
                if ($line -match 'worker=(\d+) jobs=(\d+) work_ns=(\d+) idle_ns=(\d+) barrier_ns=(\d+) slack_ns=(\d+)') {
                    $workers+= [pscustomobject]@{worker=[int]$Matches[1]; jobs=[long]$Matches[2]
                        work_ns=[long]$Matches[3]; idle_ns=[long]$Matches[4]
                        barrier_ns=[long]$Matches[5]; slack_ns=[long]$Matches[6]}
                }
            }
            if (!$NoProfile -and $workers.Count -ne [int]$threads) { throw "Perfil incompleto: $mode" }
            $results+= [pscustomobject]@{round=$round; mode=$mode; decode=[double]$fields.decode_tok_s
                wall_s=$run.wall_s; cpu_s=$run.cpu_s; workers=$workers}
            $label=if ($NoProfile) {'pool-uninstrumented'} else {'pool-profile'}
            $results | ConvertTo-Json -Depth 6 | Set-Content "target/q8-long/$label.json"
            Write-Output "round=$round mode=$mode decode=$($fields.decode_tok_s)"
        }
    }
} finally {
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,$saved[$name],'Process') }
}
