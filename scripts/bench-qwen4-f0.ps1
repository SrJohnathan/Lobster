param(
    [string]$Model = 'E:\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',
    [string]$Lobster = 'target/release/lobster.exe',
    [string]$LlamaCpu = 'target/llama-nmake/bin/llama-completion.exe',
    [string]$LlamaVulkan = 'target/llama-vulkan/bin/Release/llama-completion.exe',
    [int]$Rounds = 5,
    [int]$Threads = 4,
    [string]$Mask = '0x55',
    [int]$Warmup = 1,
    [string]$Out = 'target/qwen4-f0.json'
)

# Régua F0 do plano docs/qwen4-moe.md: Qwen4 35B-A3B em CPU (Lobster e
# llama.cpp) e no híbrido do llama.cpp (densos na GPU, especialistas no CPU:
# -ngl 99 -cmoe), no mesmo contexto e sem MTP. Os motores rodam intercalados,
# com os 4 threads fixados nos P-cores (máscara 0x55), e o resultado é a
# mediana e a faixa de 5 rodadas em tok/s e ms/token. Execute da raiz do
# workspace após o build release.

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Model)) { throw "modelo não encontrado: $Model" }
if (-not (Test-Path -LiteralPath $Lobster)) { throw "binário não encontrado: $Lobster" }
if (-not (Test-Path -LiteralPath $LlamaCpu)) { throw "binário não encontrado: $LlamaCpu" }
if (-not (Test-Path -LiteralPath $LlamaVulkan)) { throw "binário não encontrado: $LlamaVulkan" }
$AffinityMask = [Convert]::ToInt64($Mask.Substring(2), 16)

# Prompts em texto para o llama-completion; a contagem efetiva de tokens vem
# da própria saída do llama.cpp (prompt eval time) e é registrada no JSON.
$cases = @(
    @{ name = 'p16_g16_c128'; prompt = 16; gen = 16; context = 128; text = 'Explain in one short sentence why the sky is blue.' },
    @{ name = 'p128_g16_c256'; prompt = 128; gen = 16; context = 256; text = (('The quick brown fox jumps over the lazy dog. ' * 16) -join '') }
)
$engines = @(
    @{ name = 'lobster_cpu'; kind = 'lobster' },
    @{ name = 'llama_cpu'; kind = 'llama'; exe = $LlamaCpu; ngl = '0'; extra = @() },
    @{ name = 'llama_hibrido'; kind = 'llama'; exe = $LlamaVulkan; ngl = '99'; extra = @('-cmoe') }
)
$results = @()

# Executa um processo nativo com afinidade de CPU fixa e captura stdout/stderr.
function Invoke-Native([string]$Exe, [string]$Arguments) {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = (Resolve-Path $Exe).Path
    $info.Arguments = $Arguments
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $proc = [Diagnostics.Process]::new()
    $proc.StartInfo = $info
    [void]$proc.Start()
    try { $proc.ProcessorAffinity = [IntPtr]$script:AffinityMask } catch { }
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    $proc.WaitForExit()
    $run = [pscustomobject]@{ code = $proc.ExitCode; out = $outTask.Result; err = $errTask.Result }
    $proc.Dispose()
    return $run
}

function Invoke-Lobster([hashtable]$case) {
    $env:LOBSTER_QWEN4_MTP = '0'
    $quoted = '"' + (Resolve-Path $Model).Path + '"'
    $argLine = "bench $quoted --prompt $($case.prompt) --gen $($case.gen) --context $($case.context) --threads $Threads --backend cpu"
    $run = Invoke-Native $Lobster $argLine
    if ($run.code -ne 0) { throw "lobster falhou ($($case.name)): $($run.err)" }
    $fields = @{}
    foreach ($line in ($run.out -split "`r?`n")) {
        if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1].Trim()] = $Matches[2].Trim() }
    }
    [pscustomobject]@{
        prefill_tok_s = [double]$fields.prefill_tok_s
        decode_tok_s = [double]$fields.decode_tok_s
        prompt_tokens = [int]$fields.prompt_tokens
        gen_tokens = [int]$fields.gen_tokens
    }
}

function Invoke-Llama([hashtable]$engine, [hashtable]$case) {
    $quoted = '"' + (Resolve-Path $Model).Path + '"'
    $parts = @('-m', $quoted, '-p', ('"' + $case.text + '"'), '-n', $case.gen, '-c', $case.context,
        '-ngl', $engine.ngl, '-t', $Threads, '-C', $Mask,
        '--temp', '0', '--seed', '0', '--no-display-prompt', '--simple-io', '-no-cnv', '--ignore-eos')
    $parts += $engine.extra
    $run = Invoke-Native $engine.exe ($parts -join ' ')
    if ($run.code -ne 0) { throw "llama falhou ($($engine.name), $($case.name)): $($run.err)" }
    $all = $run.out + "`n" + $run.err
    $promptRate = $null; $promptTokens = $null; $promptMs = $null
    $evalRate = $null; $evalRuns = $null; $evalMs = $null
    foreach ($line in ($all -split "`r?`n")) {
        if ($line -match 'prompt eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) tokens\s*\(\s*([0-9.]+) ms per token,\s*([0-9.]+) tokens per second\)') {
            $promptMs = [double]$Matches[1]; $promptTokens = [int]$Matches[2]; $promptRate = [double]$Matches[4]
        }
        if ($line -match 'common_perf_print:\s+eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) runs\s*\(\s*([0-9.]+) ms per token,\s*([0-9.]+) tokens per second\)') {
            $evalMs = [double]$Matches[1]; $evalRuns = [int]$Matches[2]; $evalRate = [double]$Matches[4]
        }
    }
    if ($null -eq $promptRate -or $null -eq $evalRate) { throw "saída do llama sem tempos ($($engine.name), $($case.name))" }
    [pscustomobject]@{
        prefill_tok_s = $promptRate
        decode_tok_s = $evalRate
        prompt_tokens = $promptTokens
        gen_tokens = $evalRuns
    }
}

function Invoke-Engine([hashtable]$engine, [hashtable]$case) {
    if ($engine.kind -eq 'lobster') { return Invoke-Lobster $case }
    return Invoke-Llama $engine $case
}

if ($Warmup -gt 0) {
    # Aquece o cache de páginas do mmap (35 GB) e as pipelines Vulkan.
    foreach ($engine in $engines) {
        [void](Invoke-Engine $engine $cases[$cases.Count - 1])
        Write-Output "warmup $($engine.name)"
    }
}

foreach ($case in $cases) {
    for ($round = 0; $round -lt $Rounds; $round++) {
        $order = @()
        for ($i = 0; $i -lt $engines.Count; $i++) {
            $order += $engines[($i + $round) % $engines.Count]
        }
        foreach ($engine in $order) {
            $values = Invoke-Engine $engine $case
            $results += [pscustomobject]@{
                case = $case.name
                engine = $engine.name
                round = $round + 1
                prompt_tokens = $values.prompt_tokens
                gen_tokens = $values.gen_tokens
                prefill_tok_s = $values.prefill_tok_s
                decode_tok_s = $values.decode_tok_s
                prefill_ms_tok = 1000.0 / $values.prefill_tok_s
                decode_ms_tok = 1000.0 / $values.decode_tok_s
            }
            $dir = Split-Path -Parent $Out
            if ($dir) { New-Item -ItemType Directory -Force $dir | Out-Null }
            $results | ConvertTo-Json | Set-Content -LiteralPath $Out
            Write-Output ("case={0} round={1} engine={2} prefill={3:N1} decode={4:N1}" -f $case.name, ($round + 1), $engine.name, $values.prefill_tok_s, $values.decode_tok_s)
        }
    }
}

function Get-MedianRange([double[]]$values) {
    if ($values.Count -eq 0) { return 'n/a' }
    $sorted = $values | Sort-Object
    $mid = [int][math]::Floor($sorted.Count / 2)
    $median = if ($sorted.Count % 2 -eq 1) { $sorted[$mid] }
              else { ($sorted[$mid - 1] + $sorted[$mid]) / 2.0 }
    return ('{0:N1} [{1:N1}-{2:N1}]' -f $median, $sorted[0], $sorted[$sorted.Count - 1])
}

Write-Output ''
Write-Output 'Resumo (mediana [min-max]; tok/s e ms/token):'
foreach ($case in $cases) {
    foreach ($engine in $engines) {
        $rows = @($results | Where-Object { $_.case -eq $case.name -and $_.engine -eq $engine.name })
        $prefill = Get-MedianRange @($rows | ForEach-Object { $_.prefill_tok_s })
        $decode = Get-MedianRange @($rows | ForEach-Object { $_.decode_tok_s })
        $prefillMs = Get-MedianRange @($rows | ForEach-Object { $_.prefill_ms_tok })
        $decodeMs = Get-MedianRange @($rows | ForEach-Object { $_.decode_ms_tok })
        Write-Output ("{0,-14} {1,-14} prefill={2} tok/s ({3} ms) decode={4} tok/s ({5} ms)" -f $case.name, $engine.name, $prefill, $prefillMs, $decode, $decodeMs)
    }
}
