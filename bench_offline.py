#!/usr/bin/env python3
"""ARM64 离线基准：在 CI 里跑 agent_cpu 的两种引擎，输出可复现的耗时。

设计约束：
  · 不依赖 images_u8.npy（188 MB，不进仓库）。性能只取决于张量形状，
    所以用固定种子生成 uint8 输入；正确性已在板子上逐像素验证过。
  · 必须用 AGENT_THREADS 控制线程数 —— agent_cpu 在 import numpy **之前**
    读环境变量，所以线程数只能用环境变量传，不能用参数。
  · 每个引擎先预热，再取多次运行的中位数，避免首轮缺页/降频污染。
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import agent_cpu as A  # noqa: E402

REPEATS = int(os.environ.get("BENCH_REPEATS", "7"))


def cpu_info() -> dict:
    """尽量把这台 CI 机器到底是什么记住 —— 结论的可信度全靠它。"""
    d = {
        "platform": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "threads_env": A.THREADS,
        "cpu_count": os.cpu_count(),
        "model": A._machine_name(),
    }
    # ARM 上 /proc/cpuinfo 的 part 号能区分 Neoverse 代际
    try:
        txt = open("/proc/cpuinfo", encoding="utf-8", errors="ignore").read()
        for key in ("CPU implementer", "CPU architecture", "CPU variant",
                    "CPU part", "CPU revision"):
            for line in txt.splitlines():
                if line.lower().startswith(key.lower()):
                    d[key] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    # BLAS 后端
    try:
        cfg = np.__config__.show(mode="dicts")
        d["blas"] = cfg.get("blas", {}).get("name", "?")
    except Exception:
        d["blas"] = "?"
    return d


def make_input(seed: int = 155) -> np.ndarray:
    """固定种子 → 可复现的 256x341x9 uint8 输入。

    性能与像素取值无关；取值只影响算出来的标签。
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(A.H, A.W, 9), dtype=np.uint8)


def bench(engine_name: str, img: np.ndarray) -> dict:
    eng = A.engine(engine_name)          # 内部含一次预热
    # 再预热两轮，让缓存和频率稳定
    for _ in range(2):
        eng.run(img)

    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        eng.run(img)
        times.append((time.perf_counter() - t0) * 1000.0)

    med = statistics.median(times)
    gmacc = 9728 * A.H * A.W / 1e9
    return {
        "engine": engine_name,
        "backend": getattr(eng, "backend", engine_name),
        "median_ms": round(med, 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "stdev_ms": round(statistics.pstdev(times), 2) if len(times) > 1 else 0.0,
        "gmacs": round(gmacc / (med / 1000.0), 3),
        "runs": [round(t, 2) for t in times],
    }


def main() -> int:
    info = cpu_info()
    print("=" * 68)
    print("  机器信息")
    print("=" * 68)
    for k, v in info.items():
        print(f"  {k:>16}: {v}")
    print()

    img = make_input()
    print(f"  输入 {img.shape} {img.dtype}  重复 {REPEATS} 次/引擎\n")

    results = []
    for name in A._engines_avail():
        try:
            r = bench(name, img)
            results.append(r)
            print(f"  {name:>6}: 中位 {r['median_ms']:>7.2f} ms "
                  f"(min {r['min_ms']:>7.2f} / max {r['max_ms']:>7.2f}, "
                  f"σ {r['stdev_ms']:>5.2f})  {r['gmacs']:>6.2f} GMAC/s")
        except Exception as e:
            print(f"  {name:>6}: 跳过 ({type(e).__name__}: {str(e)[:60]})")

    out = {"machine": info, "results": results,
           "input_shape": list(img.shape), "repeats": REPEATS}
    with open("bench_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n  已写出 bench_result.json")
    # 供 CI 读的机器可解析行
    for r in results:
        print(f"RESULT\t{r['engine']}\t{r['median_ms']}\t{r['gmacs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
