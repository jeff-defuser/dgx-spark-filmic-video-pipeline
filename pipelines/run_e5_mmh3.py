#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E5 基准：mmh3 + pi-H3 1.5 (DWD) 逐镜执行器（可续跑）。

用法：
  python3 run_e5_mmh3.py --dry-run                # 只校验路径/参数并打印完整 CLI，绝不执行
  python3 run_e5_mmh3.py --dry-run --shots S1,S3
  python3 run_e5_mmh3.py                          # 实际执行（阶段 3B 用，需要独占 GPU）
  python3 run_e5_mmh3.py --shots S2 --steps 4
  python3 run_e5_mmh3.py --force                  # 忽略 e5_state.json 里已完成条目重跑

执行模式（阶段 3B）做的事：
  1. 通过安全 HTTP 接口释放显存（零中断，绝不 kill/stop 任何服务进程）：
     Studio :7870 POST /api/memory/release、ComfyUI :8188 POST /free；
     5s 后核对可用内存 >= 80 GiB，不足则放弃启动（服务保持存活）。
  2. 热保护：GPU 温度 >=85C 时暂停（SIGSTOP），降到 <75C 后继续（SIGCONT）。
  3. 依 S1-S4 顺序执行 mmh3 generate（I2V 首帧=anchor PNG，1344x768，120 帧=5.0s@24fps，
     带音频=默认音频 VAE，pi-H3 DWD patch，固定 seed），产物与真实耗时写入
     outputs/e5_mmh3/ 和 e5_state.json；已完成的镜头自动跳过（可续跑）。
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

MMH3 = Path(os.environ.get("MMH3_BIN", os.path.expanduser("~/mmh3/src/target/release/mmh3")))
MODELS = Path(os.environ.get("COMFY_MODELS_DIR", os.path.expanduser("~/comfyui/models")))  # 只读复用，绝不写入
PATCHES_DIR = Path(os.environ.get("MMH3_PATCHES_DIR", os.path.expanduser("~/mmh3/models/patches")))
MANIFEST = Path(os.environ.get("BENCH_DIR", "./bench2026")) / "manifest.json"
BENCH_DIR = MANIFEST.parent
OUT_DIR = BENCH_DIR / "outputs" / "e5_mmh3"
STATE = BENCH_DIR / "e5_state.json"

BASE_FILES = [
    MODELS / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    MODELS / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    MODELS / "vae" / "minimax_h3_video_vae_fp16.safetensors",
    MODELS / "vae" / "minimax_h3_audio_vae_fp32.safetensors",
]
PATCH_BY_STEPS = {
    2: PATCHES_DIR / "minimax_h3_pih3_1_5_2step_dwd.safetensors",
    4: PATCHES_DIR / "minimax_h3_pih3_1_5_4step_dwd.safetensors",
}

WIDTH, HEIGHT, FRAMES = 1344, 768, 120   # 5.0 s @ 24 fps
TEMP_PAUSE_C = 85                        # >= 此温度暂停
TEMP_RESUME_C = 75                       # 降到此温度以下继续
STUDIO_RELEASE_URL = "http://127.0.0.1:7870/api/memory/release"
STUDIO_MEMORY_URL = "http://127.0.0.1:7870/api/memory"
COMFY_FREE_URL = "http://127.0.0.1:8188/free"
MIN_AVAILABLE_GIB = 80.0                 # E5 启动前要求的系统可用内存


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def build_command(shot, steps, prompt_path, out_path):
    """返回准确的 mmh3 generate CLI（参数名与 mmh3 generate --help 一致）。"""
    patch = PATCH_BY_STEPS[steps]
    return [
        str(MMH3), "generate",
        "--prompt-file", str(prompt_path),
        "--out", str(out_path),
        "--models", str(MODELS),
        "--width", str(WIDTH),
        "--height", str(HEIGHT),
        "--frames", str(FRAMES),
        "--first-frame", str(Path(shot["anchor_png_abs"])),
        "--schedule", "pih3",
        "--steps", str(steps),
        "--sampler", "euler",
        "--attention", "sol",
        "--attention-precision", "int8-fp8",
        "--sparse-start", "0",
        "--dwd", str(patch),
        "--seed", str(shot["seed"]),
    ]


# ---------------------------------------------------------------- 校验（dry-run）

def check_paths(steps):
    problems = []
    if not MMH3.is_file() or not os.access(MMH3, os.X_OK):
        problems.append(f"mmh3 二进制不存在或不可执行: {MMH3}")
    if not MANIFEST.is_file():
        problems.append(f"基准清单不存在: {MANIFEST}")
    for path in BASE_FILES:
        if not path.is_file():
            problems.append(f"基础模型缺失: {path}")
    patch = PATCH_BY_STEPS[steps]
    if not patch.is_file():
        problems.append(f"pi-H3 1.5 DWD patch 缺失: {patch}")
    for code in ("S1", "S2", "S3", "S4"):
        anchor = None
        try:
            anchor = load_shots()[code]["anchor_png_abs"]
        except Exception:
            problems.append(f"{code}: manifest 读取失败")
            continue
        if not Path(anchor).is_file():
            problems.append(f"{code}: anchor PNG 不存在: {anchor}")
    return problems


def load_shots():
    with open(MANIFEST, encoding="utf-8") as fh:
        data = json.load(fh)
    return {s["code"]: s for s in data["shots"]}


def select_shots(requested):
    shots = load_shots()
    if requested is None:
        codes = ["S1", "S2", "S3", "S4"]
    else:
        codes = [c.strip().upper() for c in requested.split(",") if c.strip()]
    unknown = [c for c in codes if c not in shots]
    if unknown:
        sys.exit(f"错误: 未知镜头代号 {unknown}（可用: {list(shots)}）")
    return [(code, shots[code]) for code in codes]


def shell_quote(argv):
    import shlex
    return " ".join(shlex.quote(a) for a in argv)


def dry_run(steps, pairs):
    problems = check_paths(steps)
    print(f"== E5 mmh3 dry-run ({now_iso()}) ==")
    print(f"二进制 : {MMH3}  [{'OK' if MMH3.is_file() and os.access(MMH3, os.X_OK) else '缺失'}]")
    for path in BASE_FILES:
        print(f"基础   : {path}  [{'OK' if path.is_file() else '缺失'}]")
    patch = PATCH_BY_STEPS[steps]
    print(f"patch  : {patch}  [{'OK' if patch.is_file() else '缺失'}]  steps={steps}")
    print(f"输出   : {OUT_DIR}（dry-run 不创建、不写入任何文件）")
    print(f"规格   : {WIDTH}x{HEIGHT}, {FRAMES} 帧 = {FRAMES/24:.2f}s@24fps, 带音频, I2V 首帧, seed=manifest")
    for code, shot in pairs:
        prompt_path = OUT_DIR / "prompts" / f"{code}.txt"
        out_path = OUT_DIR / f"{code}_mmh3_pih3_1_5_{steps}step_dwd.mp4"
        argv = build_command(shot, steps, prompt_path, out_path)
        anchor = Path(shot["anchor_png_abs"])
        print(f"\n[{code}] seed={shot['seed']}  anchor={'OK' if anchor.is_file() else '缺失'}")
        print(f"  prompt-file 将写入: {prompt_path}（h3_prompt 原文，{len(shot['h3_prompt'])} 字符）")
        print(f"  out: {out_path}")
        print(f"  命令: {shell_quote(argv)}")
    if problems:
        print("\n== 校验失败 ==")
        for p in problems:
            print(" -", p)
        return 1
    print("\n== 全部校验通过（未执行任何推理）==")
    return 0


# ---------------------------------------------------------------- 端口/热保护（仅执行模式）

def _post_json(url, payload, timeout=60):
    import urllib.request
    data = json.dumps(payload).encode("utf-8") if payload is not None else b""
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def _get_json(url, timeout=30):
    import urllib.request
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def available_ram_gib():
    """系统可用内存（GiB）：优先 /proc/meminfo 的 MemAvailable，退回 free。"""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0 / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    try:
        out = subprocess.run(["free"], capture_output=True, text=True, timeout=15).stdout
        for line in out.splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                return int(parts[-2]) / 1024.0 / 1024.0   # available 列
    except Exception:
        pass
    return 0.0


def release_gpu_memory(log):
    """安全释放显存：只调 HTTP 释放接口，绝不 kill/stop :7870（Studio）或 :8188（ComfyUI）进程。"""
    try:
        status, body = _post_json(STUDIO_RELEASE_URL, {
            "modules": ["comfy", "voice", "music", "bolt"],
            "why": "E5 mmh3 基准开始前释放空闲模块",
        })
        log("Studio /api/memory/release: HTTP %s %s" % (status, body[:200]))
    except Exception as error:
        log("Studio 释放接口失败（服务保持运行，继续）: %s" % error)
    try:
        status, body = _post_json(COMFY_FREE_URL,
                                  {"unload_models": True, "free_memory": True}, timeout=120)
        log("ComfyUI /free: HTTP %s %s" % (status, body[:200]))
    except Exception as error:
        log("ComfyUI /free 失败（服务保持运行，继续）: %s" % error)

    time.sleep(5)                                    # 等释放落地，再核对可用内存
    gib = available_ram_gib()
    log("释放后可用内存: %.1f GiB（要求 >= %.0f GiB）" % (gib, MIN_AVAILABLE_GIB))
    if gib < MIN_AVAILABLE_GIB:
        log("等待 15s 后复测一次（释放可能尚未完成）")
        time.sleep(15)
        gib = available_ram_gib()
        log("复测可用内存: %.1f GiB" % gib)
    if gib < MIN_AVAILABLE_GIB:
        raise SystemExit(
            "错误: 可用内存 %.1f GiB < %.0f GiB。已放弃启动 E5；Studio/ComfyUI 进程未被触碰、零中断。"
            % (gib, MIN_AVAILABLE_GIB))
    try:
        state = _get_json(STUDIO_MEMORY_URL)
        log("Studio /api/memory: available_mb=%s headroom_mb=%s modules=%s"
            % (state.get("available_mb"), state.get("headroom_mb"),
               [m.get("name") for m in state.get("modules", [])]))
    except Exception as error:
        log("Studio /api/memory 查询失败（不影响运行）: %s" % error)
    log("服务零中断: :7870 与 :8188 进程均未被停止")


def gpu_temp_c():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=20,
        )
        return float(out.stdout.strip().splitlines()[0])
    except Exception as error:
        print(f"警告: 读取 GPU 温度失败（{error}），跳过本次热检查", flush=True)
        return None


def wait_cool(log):
    temp = gpu_temp_c()
    while temp is not None and temp >= TEMP_PAUSE_C:
        log(f"GPU {temp:.0f}C >= {TEMP_PAUSE_C}C，暂停 30s 等待降温")
        time.sleep(30)
        temp = gpu_temp_c()
    if temp is not None:
        log(f"GPU 温度 {temp:.0f}C，可运行")


class ThermalWatchdog(threading.Thread):
    """运行期间监视 GPU 温度：>=85C 时 SIGSTOP 挂起 mmh3，<75C 时 SIGCONT 恢复。"""

    def __init__(self, proc, log):
        super().__init__(daemon=True)
        self.proc = proc
        self.log = log
        self.paused = False
        self.stop_flag = threading.Event()

    def run(self):
        while not self.stop_flag.wait(10):
            if self.proc.poll() is not None:
                return
            temp = gpu_temp_c()
            if temp is None:
                continue
            if not self.paused and temp >= TEMP_PAUSE_C:
                self.paused = True
                self.log(f"GPU {temp:.0f}C >= {TEMP_PAUSE_C}C，SIGSTOP 挂起生成进程")
                try:
                    self.proc.send_signal(signal.SIGSTOP)
                except ProcessLookupError:
                    return
            elif self.paused and temp < TEMP_RESUME_C:
                self.paused = False
                self.log(f"GPU {temp:.0f}C < {TEMP_RESUME_C}C，SIGCONT 恢复生成进程")
                try:
                    self.proc.send_signal(signal.SIGCONT)
                except ProcessLookupError:
                    return


# ---------------------------------------------------------------- 执行模式

def load_state():
    if STATE.is_file():
        with open(STATE, encoding="utf-8") as fh:
            return json.load(fh)
    return {"benchmark_id": "e5_mmh3", "shots": {}}


def save_state(state):
    state["updated_at"] = now_iso()
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE)


def run_shots(steps, pairs, force):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "prompts").mkdir(exist_ok=True)
    state = load_state()
    log = lambda msg: print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    log("通过 HTTP 接口释放 Studio :7870 与 ComfyUI :8188 显存（服务零中断）")
    release_gpu_memory(log)
    wait_cool(log)

    for code, shot in pairs:
        skey = "E5_%dstep_%s" % (steps, code)   # 2step/4step 各占一键，互不覆盖
        entry = state["shots"].get(skey, {})
        if entry.get("status") == "done" and not force:
            print(f"[{code}] 已在 e5_state.json 标记 done，跳过（--force 重跑）")
            continue
        prompt_path = OUT_DIR / "prompts" / f"{code}.txt"
        prompt_path.write_text(shot["h3_prompt"], encoding="utf-8")
        out_path = OUT_DIR / f"{code}_mmh3_pih3_1_5_{steps}step_dwd.mp4"
        argv = build_command(shot, steps, prompt_path, out_path)

        entry = {"status": "running", "command": shell_quote(argv),
                 "prompt_file": str(prompt_path), "out": str(out_path),
                 "steps": steps, "seed": shot["seed"],
                 "thermal_pauses": 0, "started_at": now_iso()}
        state["shots"][skey] = entry
        save_state(state)

        log(f"[{code}] 启动 mmh3 generate")
        started = time.monotonic()
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        watchdog = ThermalWatchdog(proc, log)
        watchdog.start()
        output_lines = []
        for line in proc.stdout:
            output_lines.append(line.rstrip())
        proc.wait()
        elapsed = time.monotonic() - started
        watchdog.stop_flag.set()
        watchdog.join(timeout=15)
        entry["thermal_pauses"] += watchdog.paused and 1 or 0
        entry["elapsed_s"] = round(elapsed, 2)
        entry["ended_at"] = now_iso()
        entry["stdout_tail"] = output_lines[-20:]
        if proc.returncode == 0 and out_path.is_file():
            entry["status"] = "done"
            entry["bytes"] = out_path.stat().st_size
            log(f"[{code}] 完成: {out_path} ({out_path.stat().st_size/1e6:.1f} MB, {elapsed:.1f}s)")
        else:
            entry["status"] = "failed"
            entry["returncode"] = proc.returncode
            log(f"[{code}] 失败 rc={proc.returncode}（详见 e5_state.json）")
        save_state(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="只校验路径与参数并打印完整 CLI，不执行任何推理")
    parser.add_argument("--shots", default=None,
                        help="逗号分隔的镜头代号，如 S1,S2（默认全部 S1-S4）")
    parser.add_argument("--steps", type=int, default=2, choices=(2, 4),
                        help="pi-H3 1.5 DWD 的步数，选择对应 patch（默认 2）")
    parser.add_argument("--force", action="store_true",
                        help="忽略 e5_state.json 中已完成条目，强制重跑")
    args = parser.parse_args()

    pairs = select_shots(args.shots)
    if args.dry_run:
        return dry_run(args.steps, pairs)
    if os.geteuid() == 0:
        sys.exit("错误: 不要以 root 运行")
    run_shots(args.steps, pairs, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
