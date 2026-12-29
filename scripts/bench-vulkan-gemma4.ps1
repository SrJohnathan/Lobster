# Régua intercalada do Gemma 4 E2B: Vulkan contra CPU 6 threads.
# Uso: powershell -NoProfile -File scripts/bench-vulkan-gemma4.ps1 [-Rounds 5]
param(
    [string]$Model = 'E:\gemma-4-E2B-it-Q4_K_M.gguf',
    [int]$Rounds = 5
)

$exe = '.\target\release\lobster.exe'
$cases = @(
    @{ name = 'p4 g2'; prompt = 4; gen = 2 },
    @{ name = 'p128 g16'; prompt = 128; gen = 16 }
)

function Measure-Run([string]$backend, [int]$prompt, [int]$gen) {
    $args = @('bench', $Model, '--prompt', $prompt, '--gen', $gen, '--context', '256', '--backend', $backend)
    if ($backend -eq 'cpu') { $args += @('--threads', '6') }
    $out = & $exe @args 2>&1
    if ($LASTEXITCODE -ne 0) { throw ($out -join "`n") }
    $prefill = ($out | Select-String 'prefill_tok_s').ToString().Split(':')[1].Trim()
    $decode = ($out | Select-String 'decode_tok_s').ToString().Split(':')[1].Trim()
    return [pscustomobject]@{ prefill = [double]$prefill; decode = [double]$decode }
}

foreach ($case in $cases) {
    $vulkanPrefill = @(); $vulkanDecode = @(); $cpuPrefill = @(); $cpuDecode = @()
    for ($i = 0; $i -lt $Rounds; $i++) {
        $v = Measure-Run 'vulkan' $case.prompt $case.gen
        $c = Measure-Run 'cpu' $case.prompt $case.gen
        $vulkanPrefill += $v.prefill; $vulkanDecode += $v.decode
        $cpuPrefill += $c.prefill; $cpuDecode += $c.decode
    }
    foreach ($series in @(
            @('vulkan prefill', $vulkanPrefill),
            @('vulkan decode', $vulkanDecode),
            @('cpu prefill', $cpuPrefill),
            @('cpu decode', $cpuDecode))) {
        $values = $series[1] | Sort-Object
        $median = $values[[int][math]::Floor($values.Count / 2)]
        Write-Output ("{0,-6} {1,-16} mediana {2,7:N1} [{3,7:N1} - {4,7:N1}] tok/s" -f $case.name, $series[0], $median, $values[0], $values[-1])
    }
}
