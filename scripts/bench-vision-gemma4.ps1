# Régua do encoder visual Gemma 4 (mmproj F16) com a imagem do vendor.
# Uso: powershell -NoProfile -File scripts/bench-vision-gemma4.ps1 [-Rounds 3]
# Mede tempo de encode (LOBSTER_VISION_PROFILE=1), tempo de parede, pico de RAM
# do processo e a descrição gerada em cada rodada, para CPU e Vulkan.
param(
    [string]$Model = 'E:\gemma-4-E2B-it-Q4_K_M.gguf',
    [string]$Mmproj = 'E:\mmproj-F16-gemma.gguf',
    [string]$Image = 'vendor\irom man.png',
    [string]$Prompt = '<image>Describe la imagen.',
    [int]$Rounds = 3,
    [int]$MaxTokens = 1,
    [int]$Context = 1024,
    [string[]]$Backends = @('cpu', 'vulkan')
)

$exe = '.\target\release\lobster.exe'
if (-not (Test-Path $exe)) { throw "binário ausente: $exe (rode cargo build --release)" }

function Measure-Vision([string]$backend) {
    $stdout = [IO.Path]::GetTempFileName()
    $stderr = [IO.Path]::GetTempFileName()
    $previous = $env:LOBSTER_VISION_PROFILE
    $env:LOBSTER_VISION_PROFILE = '1'
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $peak = 0
    try {
        $process = Start-Process -FilePath $exe -NoNewWindow -PassThru `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr `
            -ArgumentList @('generate', "`"$Model`"", '--mmproj', "`"$Mmproj`"", '--image', "`"$Image`"",
                '--prompt', "`"$Prompt`"", '--max', "$MaxTokens", '--context', "$Context",
                '--backend', $backend)
        # Amostra o pico de RAM enquanto o processo está vivo (o objeto após
        # sair não traz mais a propriedade no PowerShell 5.1).
        while (-not $process.HasExited) {
            $live = Get-Process -Id $process.Id -ErrorAction SilentlyContinue
            if ($null -ne $live -and $live.PeakWorkingSet64 -gt $peak) { $peak = $live.PeakWorkingSet64 }
            Start-Sleep -Milliseconds 100
        }
        $process.WaitForExit()
        $exit = $process.ExitCode
        if ($null -eq $exit) { $exit = 0 }
        $watch.Stop()
    } finally {
        $watch.Stop()
        if ($null -eq $previous) { Remove-Item Env:LOBSTER_VISION_PROFILE -ErrorAction SilentlyContinue }
        else { $env:LOBSTER_VISION_PROFILE = $previous }
    }
    $out = (Get-Content -Raw -ErrorAction SilentlyContinue $stdout)
    $err = (Get-Content -Raw -ErrorAction SilentlyContinue $stderr)
    Remove-Item $stdout, $stderr -ErrorAction SilentlyContinue
    $encode = $null
    if ($err -match 'vision profile:.*total=([0-9.]+)s') { $encode = [double]$Matches[1] }
    if ($exit -ne 0 -or $null -eq $encode) { throw "backend $backend falhou (código $exit):`n$err" }
    $text = (($out -split "`r?`n") | Where-Object { $_.Trim() -ne '' } | Select-Object -Last 1)
    return [pscustomobject]@{
        Encode = $encode
        Wall = $watch.Elapsed.TotalSeconds
        PeakMb = $peak / 1MB
        Text = "$text".Trim()
    }
}

function Get-Median($values) {
    $sorted = $values | Sort-Object
    return $sorted[[int][math]::Floor($sorted.Count / 2)]
}

foreach ($backend in $Backends) {
    $runs = @()
    for ($i = 0; $i -lt $Rounds; $i++) {
        $r = Measure-Vision $backend
        $runs += $r
        Write-Output ("{0,-6} rodada {1}: encode {2,6:N2} s | parede {3,6:N2} s | pico RAM {4,7:N1} MB | {5}" -f `
            $backend, ($i + 1), $r.Encode, $r.Wall, $r.PeakMb, $r.Text)
    }
    $encodes = @($runs | Where-Object { $null -ne $_.Encode } | ForEach-Object { $_.Encode })
    $walls = @($runs | ForEach-Object { $_.Wall })
    $peaks = @($runs | ForEach-Object { $_.PeakMb })
    if ($encodes.Count -gt 0) {
        $sorted = $encodes | Sort-Object
        Write-Output ("{0,-6} encode: mediana {1,6:N2} s [{2:N2} - {3:N2}] | parede mediana {4,6:N2} s | pico RAM máximo {5,7:N1} MB" -f `
            $backend, (Get-Median $encodes), $sorted[0], $sorted[-1], (Get-Median $walls), ($peaks | Measure-Object -Maximum).Maximum)
    }
    Write-Output ''
}
Write-Output 'Pico de VRAM do encoder (Vulkan): buffer F16 transitório do maior peso = v.blk.*.ffn_up.weight [768, 3072] F16 = 4.718.592 bytes (~4,5 MiB),'
Write-Output 'mais ativações transitórias do mat_mul (entrada 2457x768 F32 ~7,5 MB + saída 2457x3072 F32 ~30,2 MB); sem cache LRU e sem pesos residentes.'
