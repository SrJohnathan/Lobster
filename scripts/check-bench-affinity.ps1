param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$LlamaBench
)

# Amostra as máscaras reais do processo e de suas threads no Windows.
$ErrorActionPreference = 'Stop'
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class ThreadAffinitySample {
    [StructLayout(LayoutKind.Sequential)]
    struct GroupAffinity {
        public UIntPtr Mask;
        public ushort Group, Reserved0, Reserved1, Reserved2;
    }
    [DllImport("kernel32.dll")] static extern IntPtr OpenThread(uint access, bool inherit, uint id);
    [DllImport("kernel32.dll")] static extern bool GetThreadGroupAffinity(IntPtr thread, out GroupAffinity affinity);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    public static string Mask(int id) {
        IntPtr h = OpenThread(0x0040, false, (uint)id);
        if (h == IntPtr.Zero) return "unavailable";
        try {
            GroupAffinity a;
            return GetThreadGroupAffinity(h, out a) ? "0x" + a.Mask.ToUInt64().ToString("X") : "unavailable";
        } finally { CloseHandle(h); }
    }
}
'@
$parent = [Diagnostics.Process]::GetCurrentProcess()
$original = $parent.ProcessorAffinity
try {
    $parent.ProcessorAffinity = [IntPtr]0x555
    $engines = @(
        @{name='lobster'; exe='target/release/lobster.exe'; args=@('bench',('"{0}"' -f $Model),'--prompt','256','--gen','64','--context','512','--threads','6')},
        @{name='llama'; exe=$LlamaBench; args=@('-m',('"{0}"' -f $Model),'-p','512','-n','128','-t','6','-C','0x555','--cpu-strict','1','-ngl','0','-r','3')}
    )
    foreach ($engine in $engines) {
        $proc = Start-Process -FilePath $engine.exe -ArgumentList $engine.args -PassThru -NoNewWindow -RedirectStandardOutput "target/$($engine.name)-affinity-out.log" -RedirectStandardError "target/$($engine.name)-affinity-err.log"
        $samples = @()
        for ($i=0; $i -lt 100 -and !$proc.HasExited; $i++) {
            try {
                $proc.Refresh()
                $masks = @($proc.Threads | ForEach-Object { [ThreadAffinitySample]::Mask($_.Id) } | Sort-Object -Unique)
                $samples += [pscustomobject]@{process=('0x{0:X}' -f $proc.ProcessorAffinity.ToInt64()); threads=($masks -join ',')}
            } catch { break }
            Start-Sleep -Milliseconds 50
        }
        $proc.WaitForExit()
        "$($engine.name) exit=$($proc.ExitCode)"
        $samples | Group-Object process,threads | Sort-Object Count -Descending | Select-Object -First 5 Count,Name | Format-List
    }
} finally { $parent.ProcessorAffinity = $original }
