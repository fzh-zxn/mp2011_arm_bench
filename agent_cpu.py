#!/usr/bin/env python3
"""CPU 对比节点：在任意一台机器上跑真实 CPU 推理，供板上对比页调用。

**零依赖**：只用 Python 标准库 + numpy（numpy 一般已自带）。

    python agent_cpu.py                 # 默认 0.0.0.0:8300

板上对比页把「对比组」选成「外部 CPU 真机」后，
会向 http://<这台机器的IP>:8300/api/run 发图，由**这台机器真实计算**并返回耗时。

单张耗时取决于机器：
    本板 A53 @1.2G   约 2150 ms
    树莓派 5         约 150–200 ms（估）
    笔记本 i5 (AVX2)  约 40 ms（按 h128 实测折算）
以实测为准。

接口：
    GET  /api/health          健康检查 + 机器信息
    GET  /api/weights         权重（一次性下发）
    POST /api/run             送一张图，返回耗时与预测
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import struct
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np   # 模块级导入：TorchEngine / Engine 都直接用 np

# 线程数：用环境变量控制，命令行 --threads 会覆盖。
# 必须在 import numpy 之前设置，否则 BLAS 已经初始化。
THREADS = int(os.environ.get("AGENT_THREADS", "1") or 1)
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = str(THREADS)

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights.json"
_ENG: dict = {}

H, W = 256, 341          # 输入图像尺寸
NEED = H * W * 9         # 每张图字节数


def _machine_name() -> str:
    """跨平台机器名：优先 CPU 型号。"""
    p = Path("/proc/device-tree/model")
    if p.exists():
        try:
            return p.read_bytes().decode(errors="ignore").strip("\x00").strip()
        except Exception:
            pass
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    if platform.system() == "Darwin":
        import subprocess
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
    if platform.system() == "Windows":
        try:
            return os.environ.get("PROCESSOR_IDENTIFIER", "") or platform.machine()
        except Exception:
            pass
    return platform.machine()


class Engine:
    """tiny 网络：conv1(9→64,3x3) + head(64→7,1x1)，整数前向。"""

    def __init__(self, w: dict):
        import numpy as np
        self.np = np

        def dec(s, shape):
            a = np.frombuffer(base64.b64decode(s), dtype=np.uint8)
            # 必须转 float32：若保持 int32，与 float32 的 activations
            # 相乘时 numpy 会提升为 float64，走慢 3 倍的 BLAS 路径。
            return a.reshape(shape).astype(np.float32)

        w1 = dec(w["w1"], w["w1_shape"])
        w3 = dec(w["w3"], w["w3_shape"])
        self.shift = w["shift"]
        # 预展开 3x3 成矩阵，避免每次前向重复拼接
        self.m1 = np.concatenate(
            [w1[:, :, kh, kw] for kh in range(3) for kw in range(3)], axis=1)
        self.w3m = w3[:, :, 0, 0]

    def run(self, img_hwc):
        np = self.np
        h, w0 = img_hwc.shape[:2]
        x = np.ascontiguousarray(img_hwc.transpose(2, 0, 1)).astype(np.float32)
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        col = np.concatenate(
            [xp[:, kh:kh + h, kw:kw + w0].reshape(x.shape[0], -1)
             for kh in range(3) for kw in range(3)], 0)
        y = (self.m1 @ col).reshape(-1, h, w0)
        y = np.clip(np.maximum(np.floor(y).astype(np.int32) >> self.shift[0],
                               0), 0, 255)
        lg = np.floor(self.w3m @ y.reshape(y.shape[0], -1)
                      .astype(np.float32)).astype(np.int32) >> self.shift[1]
        lg = np.clip(lg, -128, 127).reshape(-1, h, w0)
        return np.argmax(lg[:7], axis=0)


def engine(name: str = "numpy"):
    """取引擎实例（按实现名缓存）。支持 numpy / torch。"""
    key = (name or "numpy").lower()
    if _ENG.get(key) is None:
        import numpy as np
        # 先校验引擎可用性，再读权重 —— 否则没装 torch 时会先报「缺权重」
        if key == "torch" and not _torch_ver():
            raise RuntimeError("这台机器没装 torch（pip install torch）")
        if not WEIGHTS.exists():
            raise FileNotFoundError(f"缺 {WEIGHTS}")
        blob = json.loads(WEIGHTS.read_text(encoding="utf-8"))
        w = blob.get("tiny") or blob
        if key == "torch":
            _ENG[key] = TorchEngine(w)
        else:
            _ENG[key] = Engine(w)
        _ENG[key].run(np.ones((H, W, 9), np.uint8))   # 预热
    return _ENG[key]


def find_lhm() -> dict:
    """Windows：找出 LibreHardwareMonitor 的安装位置与 WMI 状态。

    装好后找不到程序，通常是 winget 装成了 Portable 包，
    或者快捷方式没进开始菜单。这里直接搜常见位置。
    """
    out = {"platform": platform.system(), "found": [], "wmi_ok": False,
           "wmi_note": "", "hint": ""}
    if out["platform"] != "Windows":
        out["hint"] = "非 Windows，无需 LHM"
        return out

    # 1) 搜常见安装路径
    cands = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "LibreHardwareMonitor",
        Path(os.environ.get("LOCALAPPDATA", "")) / "LibreHardwareMonitor",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet"
        / "Packages",
        Path(r"C:\LibreHardwareMonitor"),
        Path(os.environ.get("USERPROFILE", "")) / "Downloads",
    ]
    seen = set()
    for base in cands:
        if not base.exists():
            continue
        try:
            if base.name == "Packages":
                for sub in base.glob("LibreHardwareMonitor*"):
                    for exe in sub.rglob("LibreHardwareMonitor*.exe"):
                        s = str(exe)
                        if s not in seen:
                            seen.add(s)
                            out["found"].append(s)
            else:
                for exe in base.glob("LibreHardwareMonitor*.exe"):
                    s = str(exe)
                    if s not in seen:
                        seen.add(s)
                        out["found"].append(s)
        except Exception:
            pass

    # 2) 查 WMI 命名空间是否已注册
    try:
        ps = ("try{ Get-CimInstance -Namespace root/LibreHardwareMonitor "
              "-ClassName Sensor -ErrorAction Stop | "
              "Select-Object -First 1 | Out-Null; 'OK' } "
              "catch { 'NO' }")
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=15)
        ok = (r.stdout or "").strip().endswith("OK")
        out["wmi_ok"] = ok
        out["wmi_note"] = "WMI 已注册" if ok else "WMI 未注册（需在 LHM 里勾选 Enable WMI Provider）"
    except Exception as e:
        out["wmi_note"] = f"查询失败: {str(e)[:60]}"

    # 3) 给建议
    if out["found"]:
        out["hint"] = ("双击第一个路径的 exe（以管理员运行），"
                       "然后在 Options 里勾选 Enable WMI Provider")
    else:
        out["hint"] = ("没找到 exe。可在开始菜单搜 LibreHardwareMonitor，"
                       "或用 winget list LibreHardwareMonitor 确认是否装上")
    return out


def probe_power() -> dict:
    """本机功耗（Windows 走 LibreHardwareMonitor WMI，Linux 走 RAPL）。"""
    try:
        import power_probe
        r = power_probe.read_power()
    except Exception as e:
        r = {"ok": False, "watts": None,
             "note": f"power_probe 不可用: {str(e)[:60]}"}
    r["platform"] = platform.system()
    return r


def _torch_ver() -> str:
    try:
        import torch
        return torch.__version__
    except Exception:
        return ""


def _engines_avail() -> list:
    """只列出这台机器真能跑的实现，UI 不会给出选了就报错的选项。"""
    e = ["numpy"]
    if _torch_ver():
        e.append("torch")
    return e


class TorchEngine:
    """PyTorch 版前向：业界公认的最优实现，用于验证 numpy 版是否「故意慢」。

    与 numpy 版语义完全一致（同一套量化权重、同样的移位），
    区别只在卷积由 torch.nn.functional.conv2d 完成。
    """

    def __init__(self, w: dict):
        import torch
        self.torch = torch
        self.shift = w["shift"]

        def dec(s, shape):
            a = np.frombuffer(base64.b64decode(s), dtype=np.uint8)
            return a.reshape(shape).astype(np.float32)
        self.w1 = self._t(dec(w["w1"], w["w1_shape"]))     # (64,9,3,3)
        self.w3 = self._t(dec(w["w3"], w["w3_shape"]))     # (7,64,1,1)

    def _t(self, a):
        import torch
        return torch.from_numpy(np.ascontiguousarray(a))

    def run(self, img_hwc):
        import torch
        import torch.nn.functional as F
        x = self._t(img_hwc.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0)
        r1 = torch.floor(F.conv2d(x, self.w1, padding=1)).to(torch.int32)
        y = torch.clamp(r1 >> int(self.shift[0]), 0, 255).float()
        lg = torch.floor(F.conv2d(y, self.w3)).to(torch.int32)
        lg = torch.clamp(lg >> int(self.shift[1]), -128, 127).squeeze(0).numpy()
        return np.argmax(lg[:7], axis=0)


def _diag() -> dict:
    """诊断 BLAS 后端与并行效果。

    重点回答：numpy 多线程为何无效。
    """
    import time
    out = {"threads_env": THREADS, "numpy": np.__version__}
    # BLAS 后端
    try:
        cfg = np.__config__.show(mode="dicts")
        blas = cfg.get("blas", {})
        out["blas_name"] = blas.get("name", "?")
        out["blas_version"] = blas.get("version", "?")
    except Exception as e:
        out["blas_name"] = f"未知({e})"

    # 小矩阵（144xN）与大矩阵（1024）吞吐对比
    rng = np.random.default_rng(0)
    for tag, shape in (("small_144x2048x512", (144, 2048, 512)),
                       ("big_1024", (1024, 1024, 1024))):
        m, k, n = shape
        a = rng.random((m, k), dtype=np.float32)
        b = rng.random((k, n), dtype=np.float32)
        a @ b
        t = time.perf_counter()
        for _ in range(3):
            a @ b
        dt = (time.perf_counter() - t) / 3
        gflops = 2 * m * k * n / dt / 1e9
        out[tag] = f"{gflops:.1f} GFLOPS"
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("  %s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/health":
            try:
                import numpy as _np
                nv = _np.__version__
            except Exception:
                nv = "?"
            self._json(200, {
                "ok": True,
                "model": _machine_name(),
                "machine": platform.machine(),
                "cpu": platform.processor() or platform.machine(),
                "python": platform.python_version(),
                "numpy": nv,
                "threads": THREADS,
                "torch": _torch_ver(),
                "engines": _engines_avail(),
            })
        elif p == "/api/diag":
            # 诊断：BLAS 后端、线程、小矩阵实测吞吐
            self._json(200, _diag())
        elif p == "/api/power":
            # 让这台机器**自己上报**功耗（板子无法远程读它的功率表）
            self._json(200, probe_power())
        elif p == "/api/lhm_raw":
            # 调试：dump LHM data.json 的结构，排查字段名不匹配
            try:
                import power_probe
                d = power_probe.lhm_dump()
            except Exception as e:
                d = {"ok": False, "note": f"{type(e).__name__}: {e}"}
            self._json(200, d)
        elif p == "/api/find_lhm":
            # 帮忙定位 LibreHardwareMonitor 装到哪了、WMI 是否已注册
            self._json(200, find_lhm())
        elif p == "/api/weights":
            if not WEIGHTS.exists():
                self._json(404, {"error": "缺 weights.json"})
                return
            self._send(200, WEIGHTS.read_bytes())
        else:
            self._json(404, {"error": f"未知路径 {p}"})

    def do_POST(self):
        p = self.path.split("?")[0]
        if p != "/api/run":
            self._json(404, {"error": f"未知路径 {p}"})
            return

        from urllib.parse import parse_qs, urlparse
        q = parse_qs(urlparse(self.path).query)
        eng_name = (q.get("engine", ["numpy"])[0] or "numpy").lower()

        n = int(self.headers.get("Content-Length") or 0)
        if n != NEED:
            self._json(400, {"error": f"数据长度 {n}，应为 {NEED}"})
            return
        raw = self.rfile.read(NEED)

        try:
            eng = engine(eng_name)
        except Exception as e:
            self._json(500, {"error": str(e)})
            return

        import numpy as np
        img = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 9)

        t0 = time.perf_counter()
        pred = eng.run(img)
        ms = (time.perf_counter() - t0) * 1000

        gmacc = 9728 * H * W / 1e9
        self._json(200, {
            "engine": eng_name,
            "backend": getattr(eng, "backend", eng_name),
            "ms": round(ms, 1),
            "gmacc": round(gmacc, 6),
            "gmacs": round(gmacc / (ms / 1000), 3),
            "pred_b64": base64.b64encode(pred.astype(np.uint8).tobytes()).decode(),
            "shape": [H, W],
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--weights", default="")
    ap.add_argument("--threads", type=int, default=0,
                    help="BLAS 线程数；0=读环境变量 AGENT_THREADS，默认 1")
    args = ap.parse_args()

    global WEIGHTS, THREADS
    if args.weights:
        WEIGHTS = Path(args.weights)
    if args.threads > 0 and args.threads != THREADS:
        print("!! --threads 需在启动前通过环境变量设置，"
              "例如 AGENT_THREADS=8 python agent_cpu.py")
        print(f"   当前 THREADS={THREADS}（numpy 已按此初始化）")

    if not WEIGHTS.exists():
        print(f"!! 缺权重文件 {WEIGHTS}")
        print("   把 weights.json 放在 agent_cpu.py 同一个文件夹里")
        raise SystemExit(1)

    print("预热中…")
    engine()
    print(f"就绪：http://{args.host}:{args.port}")
    print(f"      机器：{_machine_name()}")
    print("      保持此窗口开启；Ctrl+C 退出")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
