param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$Lobster,
    [int]$Rounds=3,
    [int]$Generation=128
)

# Compara decode CPU sem afinidade. Execute na raiz do workspace.
$ErrorActionPreference='Stop'
$names=@('LOBSTER_Q8_0_INTEGER','LOBSTER_Q8_0_REPACK','LOBSTER_POOL_SCHEDULE',
    'LOBSTER_POOL_SPIN_US','LOBSTER_POOL_PROFILE')
$saved=@{}
foreach ($name in $names) { $saved[$name]=[Environment]::GetEnvironmentVariable($name,'Process') }
New-Item -ItemType Directory -Force target/q8-long | Out-Null

function Read-HostMetrics {
    $p=Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation |
        Where-Object Name -eq '_Total' | Select-Object -First 1
    [pscustomobject]@{
        frequency_mhz=$p.ProcessorFrequency
        processor_performance=$p.PercentProcessorPerformance
        utility=$p.PercentProcessorUtility
        cpu_time=$p.PercentProcessorTime
    }
}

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
    $env:LOBSTER_POOL_SCHEDULE='dynamic'
    $env:LOBSTER_POOL_PROFILE='0'
    $quoted='"' + (Resolve-Path $Model).Path + '"'
    $spins=@('0','100','1000')
    for ($round=1; $round -le $Rounds; $round++) {
        for ($offset=0; $offset -lt 3; $offset++) {
            $spin=$spins[($offset+$round-1)%3]
            $env:LOBSTER_POOL_SPIN_US=$spin
            $before=Read-HostMetrics
            $run=Invoke-BenchmarkProcess $Lobster "bench $quoted --prompt 32 --gen $Generation --context 256 --threads 6"
            $fields=@{}
            foreach ($line in ($run.stdout -split "\n")) {
                if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]]=$Matches[2].Trim() }
            }
            $after=Read-HostMetrics
            $results+= [pscustomobject]@{round=$round; spin_us=$spin; decode=[double]$fields.decode_tok_s
                wall_s=$run.wall_s; cpu_s=$run.cpu_s; before=$before; after=$after}
            $results | ConvertTo-Json -Depth 5 | Set-Content target/q8-long/spin-diagnostic.json
            Write-Output "round=$round spin=$spin decode=$($fields.decode_tok_s)"
        }
    }
} finally {
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,$saved[$name],'Process') }
}
