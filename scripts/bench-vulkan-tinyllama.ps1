param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Lobster = 'target/release/lobster.exe',
    [string]$LlamaCompletion = 'target/llama-vulkan/bin/Release/llama-completion.exe',
    [int]$Rounds = 5,
    [int]$Threads = 4,
    [string]$Out = 'target/vulkan-tinyllama.json'
)

# Régua intercalada do TinyLlama no Vulkan: Lobster Vulkan, Lobster CPU e
# llama.cpp Vulkan, alternando a ordem dos motores a cada rodada. Mede p16
# (ctx 64), p128 (ctx 256) e p16 com ctx 128; reporta mediana e faixa de
# prefill/decode em tok/s. Executar da raiz do workspace após o build release.

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Model)) { throw "modelo não encontrado: $Model" }
if (-not (Test-Path -LiteralPath $Lobster)) { throw "binário não encontrado: $Lobster" }
$hasLlama = Test-Path -LiteralPath $LlamaCompletion
$cases = @(
    @{ name='p16_c64'; prompt=16; gen=32; context=64 },
    @{ name='p128_c256'; prompt=128; gen=32; context=256 },
    @{ name='p16_c128'; prompt=16; gen=32; context=128 }
)
$engines = @('vulkan', 'cpu')
if ($hasLlama) { $engines += 'llama' }
$results = @()

# Extrai números de tempo do stderr/stdout do llama-completion.
function Get-LlamaTokensPerSecond([string[]]$lines, [string]$label) {
    foreach ($line in $lines) {
        if ($line -match "common_perf_print:\s+$label time\s*=.*?([0-9.]+)\s+tokens per second") {
            return [double]$Matches[1]
        }
    }
    return $null
}

function Invoke-Lobster([string]$backend, [hashtable]$case) {
    $output = & $Lobster bench $Model --prompt $case.prompt --gen $case.gen `
        --context $case.context --threads $Threads --backend $backend 2>$null
    if ($LASTEXITCODE -ne 0) { throw "lobster $backend falhou ($($case.name))" }
    $fields = @{}
    foreach ($line in $output) {
        if ($line -match '^([^:]+):\s*(.*)$') { $fields[$Matches[1]] = $Matches[2] }
    }
    [pscustomobject]@{
        prefill = [double]$fields.prefill_tok_s
        decode = [double]$fields.decode_tok_s
    }
}

function Invoke-Llama([hashtable]$case) {
    # O llama-completion recebe texto, não contagem de tokens; os prompts
    # abaixo têm tamanho aproximado (p16 curto; p128 longo) e a saída registra
    # os tokens efetivos nas linhas de tempo do próprio llama.cpp.
    $prompt = if ($case.prompt -le 16) {
        'The capital of France is'
    } else {
        ('The quick brown fox jumps over the lazy dog. ' * 16) -join ''
    }
    # No Windows PowerShell 5.1, stderr de processos nativos com `2>&1` vira
    # ErrorRecord; com `Stop` isso aborta o script, então relaxamos só aqui.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $lines = & $LlamaCompletion -m $Model -p $prompt -n $case.gen `
            -c $case.context -ngl 99 -fa off -ctk f32 -ctv f32 `
            --temp 0 --seed 0 --no-display-prompt --simple-io -no-cnv 2>&1 |
            ForEach-Object { "$_" }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($code -ne 0) { throw "llama-completion falhou ($($case.name))" }
    $prefill = Get-LlamaTokensPerSecond $lines 'prompt eval'
    $decode = Get-LlamaTokensPerSecond $lines 'eval'
    [pscustomobject]@{ prefill = $prefill; decode = $decode }
}

foreach ($case in $cases) {
    for ($round = 0; $round -lt $Rounds; $round++) {
        $order = @()
        for ($i = 0; $i -lt $engines.Count; $i++) {
            $order += $engines[($i + $round) % $engines.Count]
        }
        foreach ($engine in $order) {
            $values = if ($engine -eq 'llama') { Invoke-Llama $case }
                      else { Invoke-Lobster $engine $case }
            $results += [pscustomobject]@{
                case = $case.name
                engine = $engine
                round = $round + 1
                prefill_tok_s = $values.prefill
                decode_tok_s = $values.decode
            }
        }
        $dir = Split-Path -Parent $Out
        if ($dir) { New-Item -ItemType Directory -Force $dir | Out-Null }
        $results | ConvertTo-Json | Set-Content -LiteralPath $Out
        Write-Output "case=$($case.name) round=$($round + 1) order=$($order -join ',')"
    }
}

function Get-MedianRange([double[]]$values) {
    if ($values.Count -eq 0) { return 'n/a' }
    $sorted = $values | Sort-Object
    $mid = [int][math]::Floor($sorted.Count / 2)
    $median = if ($sorted.Count % 2 -eq 1) { $sorted[$mid] }
              else { ($sorted[$mid - 1] + $sorted[$mid]) / 2.0 }
    $min = $sorted[0]
    $max = $sorted[$sorted.Count - 1]
    return ('{0:N1} [{1:N1}-{2:N1}]' -f $median, $min, $max)
}

Write-Output ''
Write-Output 'Resumo (mediana [min-max] em tok/s; prefill / decode):'
foreach ($case in $cases) {
    foreach ($engine in $engines) {
        $rows = @($results | Where-Object { $_.case -eq $case.name -and $_.engine -eq $engine })
        $prefill = Get-MedianRange @($rows | ForEach-Object { $_.prefill_tok_s } | Where-Object { $null -ne $_ })
        $decode = Get-MedianRange @($rows | ForEach-Object { $_.decode_tok_s } | Where-Object { $null -ne $_ })
        Write-Output ("{0} {1,-7} prefill={2} decode={3}" -f $case.name, $engine, $prefill, $decode)
    }
}
