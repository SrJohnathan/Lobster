"""Compara matvec Q8_0 do Lobster com o GGML local, fora do motor.

Uso no Windows com as DLLs da build local do llama.cpp e o exemplo Rust compilado.
"""

import argparse
import ctypes as c
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


class InitParams(c.Structure):
    _fields_ = [("mem_size", c.c_size_t), ("mem_buffer", c.c_void_p), ("no_alloc", c.c_bool)]


class PoolParams(c.Structure):
    _fields_ = [("mask", c.c_bool * 512), ("threads", c.c_int), ("priority", c.c_int),
                ("poll", c.c_uint32), ("strict", c.c_bool), ("paused", c.c_bool)]


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def extract(model, cli, destination):
    info = subprocess.check_output([cli, "inspect", model], text=True, encoding="utf-8")
    offset = int(re.search(r"Offset dos dados: (\d+)", info)[1])
    match = re.search(r"output\.weight \| q8_0 \| \[(\d+), (\d+)\].*?offset (\d+) \| (\d+) bytes", info)
    if not match:
        raise ValueError("output.weight Q8_0 ausente")
    cols, rows, start, size = map(int, match.groups())
    with open(model, "rb") as src:
        src.seek(offset + start)
        data = src.read(size)
    if len(data) != size:
        raise ValueError("matriz truncada")
    destination.write_bytes(data)
    return rows, cols, data


def make_reference(directory, rows, cols, data, threads):
    # As DLLs são usadas exclusivamente neste processo de medição.
    base = c.CDLL(str(directory / "ggml-base.dll"))
    cpu = c.CDLL(str(directory / "ggml-cpu.dll"))
    ptr, i, size, i64 = c.c_void_p, c.c_int, c.c_size_t, c.c_int64
    init = bind(base, "ggml_init", ptr, InitParams)
    tensor = bind(base, "ggml_new_tensor_2d", ptr, ptr, i, i64, i64)
    vector = bind(base, "ggml_new_tensor_1d", ptr, ptr, i, i64)
    address = bind(base, "ggml_get_data", ptr, ptr)
    mul = bind(base, "ggml_mul_mat", ptr, ptr, ptr, ptr)
    graph = bind(base, "ggml_new_graph_custom", ptr, ptr, size, c.c_bool)
    expand = bind(base, "ggml_build_forward_expand", None, ptr, ptr)
    compute = bind(base, "ggml_backend_graph_compute", i, ptr, ptr)
    free = bind(base, "ggml_free", None, ptr)
    backend_free = bind(base, "ggml_backend_free", None, ptr)
    backend = bind(cpu, "ggml_backend_cpu_init", ptr)()
    bind(cpu, "ggml_backend_cpu_set_n_threads", None, ptr, i)(backend, threads)
    params = PoolParams()
    bind(base, "ggml_threadpool_params_init", None, c.POINTER(PoolParams), i)(c.byref(params), threads)
    pool = bind(cpu, "ggml_threadpool_new", ptr, c.POINTER(PoolParams))(c.byref(params))
    bind(cpu, "ggml_backend_cpu_set_threadpool", None, ptr, ptr)(backend, pool)
    ctx = init(InitParams(len(data) + 4 * (rows + cols) + 4 * 1024 * 1024, None, False))
    if not ctx or not backend or not pool:
        raise RuntimeError("falha ao criar referência GGML")
    weights, x = tensor(ctx, 8, cols, rows), vector(ctx, 0, cols)
    c.memmove(address(weights), data, len(data))
    values = (c.c_float * cols).from_address(address(x))
    for j in range(cols):
        values[j] = ((j * 7 % 31) - 15) / 16
    out = mul(ctx, weights, x)
    g = graph(ctx, 16, False)
    expand(g, out)

    def run(repeats):
        def once():
            status = compute(backend, g)
            if status != 0:
                raise RuntimeError(f"GGML status {status}")
        once()
        start = time.perf_counter()
        for _ in range(repeats):
            once()
        ms = (time.perf_counter() - start) * 1000 / repeats
        result = (c.c_float * rows).from_address(address(out))
        return {"ms": ms, "checksum": sum(result)}

    def close():
        backend_free(backend)
        bind(cpu, "ggml_threadpool_free", None, ptr)(pool)
        free(ctx)
    return run, close


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--cli", default="target/release/lobster.exe")
    parser.add_argument("--example", default="target/release/examples/bench_q8_matvec.exe")
    parser.add_argument("--dll-dir", default="target/gemma4-reference/bin/Release")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.threads, args.rounds, args.repeats) < 1:
        parser.error("threads, rounds e repeats precisam ser positivos")
    if args.worker:
        fixture, rows, cols, threads = args.worker
        directory = Path(args.dll_dir).resolve()
        with os.add_dll_directory(str(directory)):
            run, close = make_reference(directory, int(rows), int(cols),
                                        Path(fixture).read_bytes(), int(threads))
            try:
                print(json.dumps(run(args.repeats)))
            finally:
                close()
        return
    if not args.model:
        parser.error("informe --model")
    target = Path("target/q8-reference")
    target.mkdir(parents=True, exist_ok=True)
    fixture = target / "output-q8.bin"
    rows, cols, _ = extract(args.model, args.cli, fixture)
    results = []
    modes = ["ggml", "legacy", "integer", "repack"]
    for round_index in range(args.rounds):
        for mode in modes[round_index % 4:] + modes[:round_index % 4]:
            if mode == "ggml":
                cmd = [sys.executable, __file__, "--worker", str(fixture), str(rows), str(cols),
                       str(args.threads), "--dll-dir", args.dll_dir, "--repeats", str(args.repeats)]
                out = subprocess.check_output(cmd, text=True)
            else:
                env = os.environ.copy()
                env.update(LOBSTER_Q8_0_INTEGER="0" if mode == "legacy" else "1",
                           LOBSTER_Q8_0_REPACK="1" if mode == "repack" else "0",
                           LOBSTER_POOL_PROFILE="0", LOBSTER_POOL_SPIN_US="0",
                           LOBSTER_POOL_SCHEDULE="dynamic")
                out = subprocess.check_output([args.example, str(fixture), str(rows), str(cols),
                                               str(args.threads), str(args.repeats)], env=env, text=True)
            result = json.loads(out)
            results.append({"round": round_index, "mode": mode, **result})
            print(json.dumps(results[-1]), flush=True)
    (target / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for mode in modes:
        times = [r["ms"] for r in results if r["mode"] == mode]
        print(f"{mode}: median={statistics.median(times):.3f} min={min(times):.3f} max={max(times):.3f} ms")


if __name__ == "__main__":
    main()
