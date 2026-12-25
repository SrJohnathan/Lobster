param([Parameter(Mandatory=$true)][string]$Model, [int]$Round=0)
# Diagnóstico Windows. Fixa as seis threads mais antigas do processo filho.
# O benchmark CLI CPU normalmente cria o chamador e cinco workers primeiro.
$ErrorActionPreference='Stop'
Add-Type @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Collections.Generic;
public static class PoolPin {
    [DllImport("kernel32.dll")] static extern IntPtr OpenThread(uint access, bool inherit, uint id);
    [DllImport("kernel32.dll")] static extern UIntPtr SetThreadAffinityMask(IntPtr thread, UIntPtr mask);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    public static string Pin(int pid) {
        var pinned = new Dictionary<int,int>();
        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < 5000) {
            try {
                using (var p = Process.GetProcessById(pid)) {
                    if (p.HasExited) break;
                    var threads = new List<ProcessThread>();
                    foreach (ProcessThread t in p.Threads) threads.Add(t);
                    threads.Sort((a,b) => {
                        int cmp = a.StartTime.CompareTo(b.StartTime);
                        return cmp == 0 ? a.Id.CompareTo(b.Id) : cmp;
                    });
                    foreach (ProcessThread t in threads) {
                        if (pinned.Count == 6) break;
                        if (pinned.ContainsKey(t.Id)) continue;
                        IntPtr h = OpenThread(0x0860, false, (uint)t.Id);
                        if (h == IntPtr.Zero) continue;
                        try {
                            int index = pinned.Count;
                            if (index >= 0 && index < 6 &&
                                SetThreadAffinityMask(h, new UIntPtr(1UL << (2*index))) != UIntPtr.Zero)
                                pinned[t.Id] = index;
                        } finally { CloseHandle(h); }
                    }
                    if (pinned.Count == 6) break;
                }
            } catch (ArgumentException) { break; }
            Thread.Sleep(1);
        }
        return String.Join(",", pinned.Values);
    }
}
'@
$parent=[Diagnostics.Process]::GetCurrentProcess()
$original=$parent.ProcessorAffinity
try {
    $parent.ProcessorAffinity=[IntPtr]0x555
    $env:LOBSTER_POOL_SCHEDULE='dynamic'
    $env:LOBSTER_POOL_SPIN_US='0'
    $env:LOBSTER_POOL_PROFILE='0'
    $args=@('bench',('"{0}"' -f $Model),'--prompt','32','--gen','16','--context','64','--threads','6')
    $p=Start-Process target/release/lobster.exe -ArgumentList $args -PassThru -NoNewWindow -RedirectStandardOutput "target/pool-bench/pin-$Round.out" -RedirectStandardError "target/pool-bench/pin-$Round.err"
    $pins=[PoolPin]::Pin($p.Id)
    $p.WaitForExit()
    "pinned=$pins"
    Get-Content "target/pool-bench/pin-$Round.out"
} finally { $parent.ProcessorAffinity=$original }
