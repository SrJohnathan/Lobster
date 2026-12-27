# Amostra leituras de página do sistema durante uma execução do bench do Lobster.
# Usa as classes de contador "raw" (nomes de propriedade em inglês), que não
# dependem do idioma do Windows.
# Observação: a consulta WMI a cada 400 ms disputa CPU com o bench; use o
# resultado só para as leituras de página (as taxas tok/s saem distorcidas).
# Uso: powershell -NoProfile -File scripts/pagefaults.ps1 <modelo.gguf>
param([string]$Model = 'E:\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf')

$bench = Start-Process -FilePath '.\target\release\lobster.exe' `
    -ArgumentList @('bench', $Model, '--prompt', '16', '--gen', '8', '--context', '256', '--threads', '6') `
    -RedirectStandardOutput "$env:TEMP\lobster_bench.txt" -NoNewWindow -PassThru

$samples = @()
$prev = $null
for ($i = 0; $i -lt 80; $i++) {
    Start-Sleep -Milliseconds 400
    if ($bench.HasExited) { break }
    $mem = Get-CimInstance Win32_PerfRawData_PerfOS_Memory -ErrorAction SilentlyContinue
    if ($null -eq $mem) { continue }
    $now = @{ reads = [double]$mem.PageReadsPersec; t = [double]$mem.Timestamp_PerfTime; freq = [double]$mem.Frequency_PerfTime }
    if ($null -ne $prev) {
        $dt = ($now.t - $prev.t) / $now.freq
        if ($dt -le 0) { continue }
        $reads = ($now.reads - $prev.reads) / $dt
        $samples += [math]::Round($reads, 0)
    }
    $prev = $now
}
$bench.WaitForExit()
if ($samples.Count -eq 0) {
    Write-Output 'sem amostras'
} else {
    $stats = $samples | Measure-Object -Average -Maximum
    Write-Output ("page_reads_s media={0} max={1} amostras={2}" -f [math]::Round($stats.Average, 0), $stats.Maximum, $samples.Count)
    Write-Output ("serie: " + ($samples -join ' '))
}
Get-Content "$env:TEMP\lobster_bench.txt" | Select-String 'tok_s' | ForEach-Object { Write-Output $_.Line }
