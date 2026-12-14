#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E3 批处理：Wan 2.2 A14B I2V fp8_scaled + InstaReal。

  --mode 4step  (E3a)  Instareal_high/low 0.85 + wan2.2_i2v_A14b_*_lightx2v_4step_1022 1.0，
                       CFG 1.0，总 4 步（high 0-2 / low 2-4），默认 S1-S4。
  --mode full   (E3b)  仅 Instareal_high/low 0.85（不挂 4-step 蒸馏），
                       20 步（high 0-10 / low 10-20），CFG 3.5，默认 S1 与 S3。

节点图由 blueprints/Image to Video (Wan 2.2).json 展开成纯原生节点（无 subgraph）：
CLIPLoader(umt5,wan) / VAELoader(wan_2.1_vae) / UNETLoader(high,low) / LoraLoaderModelOnly /
ModelSamplingSD3(shift 5.0) / WanImageToVideo / KSamplerAdvanced x2 / VAEDecode / CreateVideo。
分辨率 1280x704（16 倍数），81 帧 = 5s @16fps，提示词用 manifest 的 wan_prompt（已含 Instareal. 触发词）。

只读约束：--dry-run 仅 GET /object_info，绝不 POST /prompt。
用法：
  python3 run_e3_wan22_instareal.py --dry-run --mode both
  python3 run_e3_wan22_instareal.py --mode 4step
"""# -*- coding: utf-8 -*-
import argparse, atexit, glob, json, os, re, shutil, sys, time, urllib.error, urllib.request
from pathlib import Path

COMFY = Path(os.environ.get("COMFYUI_HOME", os.path.expanduser("~/comfyui")))
COMFY_API = os.environ.get("COMFY_API_URL", "http://127.0.0.1:8188")
STUDIO_API = os.environ.get("STUDIO_API_URL", "http://127.0.0.1:7870")
BENCH = Path(os.environ.get("BENCH_DIR", "./bench2026"))
MANIFEST = BENCH / "manifest.json"
OUTPUTS = BENCH / "outputs"
INBOX = COMFY / "input" / "bench2026"
OUTPUT_CLASSES = {"SaveVideo", "SaveImage", "SaveAudio", "PreviewImage"}
DRY = False  # True 时 submit() 直接抛错：干跑绝不 POST /prompt


def log(msg):
    print(msg, flush=True)


def die(msg, code=2):
    log("ERROR: " + str(msg))
    sys.exit(code)


def http(method, url, body=None, timeout=60):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return {"raw": raw[:400].decode("utf-8", "replace")}


def object_info(timeout=120):
    return http("GET", COMFY_API + "/object_info", timeout=timeout)


# ---------------- schema helpers ----------------

def spec_meta(spec):
    if isinstance(spec, list) and spec:
        meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        return spec[0], meta
    return spec, {}


def spec_kind(spec):
    t, _ = spec_meta(spec)
    if isinstance(t, list):
        return "COMBO"
    return str(t)


def enum_options(spec):
    t, meta = spec_meta(spec)
    if isinstance(t, list):
        return list(t)
    if t == "COMBO":
        return list(meta.get("options") or [])
    if t == "COMFY_DYNAMICCOMBO_V3":
        return [o.get("key") for o in (meta.get("options") or []) if isinstance(o, dict)]
    return None


def type_ok(expected, provided):
    if not expected or not provided:
        return True
    e = set(x.strip() for x in str(expected).split(",") if x.strip())
    p = set(x.strip() for x in str(provided).split(",") if x.strip())
    if "COMFY_MATCHTYPE_V3" in e or "COMFY_MATCHTYPE_V3" in p or "*" in e or "*" in p:
        return True
    return bool(e & p)


def enum_hint(opts, n=6):
    if not opts:
        return "(空)"
    head = ", ".join(str(o) for o in opts[:n])
    return head + (", ... 共 %d 项" % len(opts) if len(opts) > n else "")


# ---------------- graph validator (dry-run) ----------------

def validate_graph(label, prompt, oi, media=None, strict_media=False):
    media = media or {}
    rep = {"label": label, "nodes": 0, "checks": 0, "enums": 0, "links": 0,
           "fail": [], "warn": [], "staged": [], "pending": [], "rows": []}

    def bad(nid, cls, msg):
        rep["fail"].append((nid, cls, msg))

    for nid, node in prompt.items():
        cls = node.get("class_type")
        inputs = node.get("inputs") or {}
        rep["nodes"] += 1
        if cls not in oi:
            bad(nid, cls, "class_type 不在 /object_info 中")
            rep["rows"].append((nid, cls, "FAIL", "unknown class_type"))
            continue
        entry = oi[cls]
        req = (entry.get("input") or {}).get("required") or {}
        opt = (entry.get("input") or {}).get("optional") or {}
        ok = True
        notes = []
        for name in req:
            rep["checks"] += 1
            if name not in inputs:
                ok = False
                bad(nid, cls, "缺少必填输入 " + name)
                notes.append("missing:" + name)
        for name, val in inputs.items():
            spec = req.get(name) if name in req else opt.get(name)
            if spec is None:
                rep["warn"].append((nid, cls, "schema 中不存在的输入 " + name))
                continue
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                rep["links"] += 1
                src = prompt.get(val[0])
                if src is None:
                    ok = False
                    bad(nid, cls, "输入 %s 指向不存在的节点 %s" % (name, val[0]))
                    notes.append("dangling:" + name)
                    continue
                outs = (oi.get(src["class_type"]) or {}).get("output") or []
                if val[1] < 0 or val[1] >= len(outs):
                    ok = False
                    bad(nid, cls, "输入 %s 槽位 %s 越界（%s 只有 %d 个输出）" % (name, val[1], src["class_type"], len(outs)))
                    continue
                if not type_ok(spec_kind(spec), outs[val[1]]):
                    ok = False
                    bad(nid, cls, "输入 %s 类型不匹配：期望 %s 实得 %s" % (name, spec_kind(spec), outs[val[1]]))
                continue
            opts = enum_options(spec)
            if opts is not None:
                rep["enums"] += 1
                plan = media.get((str(nid), name))
                if plan is not None:
                    if plan.get("pending"):
                        rep["pending"].append((nid, cls, "%s = %r ← 待 %s 产出" % (name, val, plan.get("note", ""))))
                        notes.append("pending:" + name)
                        if strict_media:
                            ok = False
                            bad(nid, cls, "输入 %s 依赖的产物尚不存在（%s）" % (name, plan.get("note", "")))
                    else:
                        src = plan.get("src")
                        if src and not os.path.exists(src):
                            ok = False
                            bad(nid, cls, "输入 %s 的源文件不存在：%s" % (name, src))
                            notes.append("nosrc:" + name)
                        else:
                            rep["staged"].append((nid, cls, "%s = %r ← 运行前从 %s 拷入 input/bench2026/" % (name, val, src)))
                            notes.append("staged:" + name)
                    continue
                if val not in opts:
                    ok = False
                    bad(nid, cls, "输入 %s 的值 %r 不在 enum 内（%s）" % (name, val, enum_hint(opts)))
                    notes.append("enum:" + name)
                continue
            kind = spec_kind(spec)
            _, meta = spec_meta(spec)
            if kind in ("INT", "FLOAT") and isinstance(val, (int, float)) and not isinstance(val, bool):
                lo, hi = meta.get("min"), meta.get("max")
                if lo is not None and val < lo:
                    ok = False
                    bad(nid, cls, "输入 %s=%s 低于下限 %s" % (name, val, lo))
                if hi is not None and val > hi:
                    ok = False
                    bad(nid, cls, "输入 %s=%s 高于上限 %s" % (name, val, hi))
        rep["rows"].append((nid, cls, "PASS" if ok else "FAIL", ", ".join(notes)))

    if not any((n.get("class_type") in OUTPUT_CLASSES) for n in prompt.values()):
        rep["fail"].append(("-", "-", "图中没有输出节点（SaveVideo/SaveImage/SaveAudio）"))
    return rep


def print_report(reps, title):
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)
    for rep in reps:
        log("--- %s  (%d nodes) ---" % (rep["label"], rep["nodes"]))
        for nid, cls, status, notes in rep["rows"]:
            log("  [%s] %-3s %-46s %s" % (status, nid, cls, notes))
        for nid, cls, msg in rep["fail"]:
            log("  !! FAIL  node %s %s: %s" % (nid, cls, msg))
    for rep in reps:
        for nid, cls, msg in rep["staged"]:
            log("  [STAGED ] %s(node %s): %s" % (cls, nid, msg))
        for nid, cls, msg in rep["pending"]:
            log("  [PENDING] %s(node %s): %s" % (cls, nid, msg))
        for nid, cls, msg in rep["warn"]:
            log("  [WARN   ] %s(node %s): %s" % (cls, nid, msg))
    agg = lambda k: sum(r[k] for r in reps)
    fails = sum(len(r["fail"]) for r in reps)
    log("")
    log("汇总: 图 %d | 节点 %d | 必填输入检查 %d | enum 文件名检查 %d | 连接/槽位检查 %d"
        % (len(reps), agg("nodes"), agg("checks"), agg("enums"), agg("links")))
    log("      STAGED %d | PENDING %d | WARN %d | FAIL %d"
        % (sum(len(r["staged"]) for r in reps), sum(len(r["pending"]) for r in reps),
           sum(len(r["warn"]) for r in reps), fails))
    log("结论: " + ("全部节点 / 必填输入 / enum 文件名 / 类型连接 校验通过" if fails == 0 else "存在 %d 项校验失败，禁止提交" % fails))
    return fails


# ---------------- 环境：热保护 / 显存 ----------------

def temps():
    vals = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            vals.append(int(open(p).read().strip()) / 1000.0)
        except Exception:
            pass
    return vals


def thermal_gate(max_c=85.0, cool_c=75.0, label=""):
    vals = temps()
    if not vals:
        log("[thermal] 无 thermal_zone 读数，跳过热保护")
        return
    hot = max(vals)
    if hot < max_c:
        log("[thermal] 最热 %.1fC < %.0fC，继续 (%s)" % (hot, max_c, label))
        return
    log("[thermal] 最热 %.1fC >= %.0fC，暂停散热，等降到 %.0fC 以下 (%s)" % (hot, max_c, cool_c, label))
    while True:
        time.sleep(20)
        hot = max(temps() or [0.0])
        if hot < cool_c:
            log("[thermal] 已降到 %.1fC，继续 (%s)" % (hot, label))
            return


def release_studio(why):
    try:
        r = http("POST", STUDIO_API + "/api/memory/release", {"modules": ["comfy"], "why": why}, timeout=60)
        log("[studio] 已请求释放显存: %s" % json.dumps(r.get("released", r), ensure_ascii=False)[:300])
    except Exception as e:
        log("[studio] 释放显存失败（继续）: %s" % e)


def free_comfy():
    try:
        http("POST", COMFY_API + "/free", {"unload_models": True, "free_memory": True}, timeout=120)
        log("[comfy] 已请求 /free 释放模型显存")
    except Exception as e:
        log("[comfy] /free 失败: %s" % e)


# ---------------- 提交 / 轮询 / 定位输出 ----------------

def submit(prompt, client_id="bench2026"):
    if DRY:
        raise RuntimeError("dry-run 禁止 POST /prompt")
    r = http("POST", COMFY_API + "/prompt", {"prompt": prompt, "client_id": client_id}, timeout=120)
    pid = r.get("prompt_id")
    if not pid:
        raise RuntimeError("提交被拒: %s" % json.dumps(r, ensure_ascii=False)[:900])
    return pid


def wait_prompt(pid, timeout_s, poll=5):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            h = http("GET", COMFY_API + "/history/" + pid, timeout=60)
        except Exception:
            time.sleep(poll)
            continue
        ent = h.get(pid)
        if ent:
            msgs = [m[0] for m in ((ent.get("status") or {}).get("messages") or [])]
            if "execution_success" in msgs:
                return {"ok": True, "entry": ent, "elapsed": time.time() - t0, "error": None}
            if "execution_error" in msgs or "execution_interrupted" in msgs:
                err = ""
                for m in ((ent.get("status") or {}).get("messages") or []):
                    if m[0] in ("execution_error", "execution_interrupted"):
                        err = json.dumps(m[1], ensure_ascii=False)[:900]
                return {"ok": False, "entry": ent, "elapsed": time.time() - t0, "error": err or "execution_error"}
        time.sleep(poll)
    return {"ok": False, "entry": None, "elapsed": time.time() - t0, "error": "timeout after %ss" % timeout_s}


def collect_outputs(ent, prefix, t0):
    """坑点：/history/<pid> 有时 outputs 为空 -> 同时按输出目录通配扫描。"""
    files = []
    for _nid, o in ((ent or {}).get("outputs") or {}).items():
        for _k, v in o.items():
            items = v if isinstance(v, list) else [v]
            for it in items:
                if isinstance(it, dict) and it.get("filename"):
                    files.append(COMFY / "output" / (it.get("subfolder") or "") / it["filename"])
    files = [p for p in files if p.exists()]
    if not files:
        cand = sorted(glob.glob(str(COMFY / "output" / prefix) + "*"), key=os.path.getmtime, reverse=True)
        files = [Path(c) for c in cand if os.path.getmtime(c) >= (t0 - 20) and Path(c).is_file()]
    return files


def stage_media(src, name):
    src = Path(src)
    if not src.exists():
        raise RuntimeError("待送显存的文件不存在: %s" % src)
    INBOX.mkdir(parents=True, exist_ok=True)
    dst = INBOX / name
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
        shutil.copy2(src, dst)
    return "bench2026/" + name


def execute(label, prompt, prefix, timeout_s, out_dir, out_name):
    thermal_gate(85.0, 75.0, label)
    t0 = time.time()
    try:
        pid = submit(prompt, "bench2026-" + label)
    except Exception as e:
        log("[%s] 提交失败: %s" % (label, e))
        return {"status": "failed", "prompt_id": None, "elapsed_s": 0.0,
                "comfy_output": None, "deliver": None, "error": "submit: %s" % e}
    log("[%s] 已提交 prompt_id=%s（队列等 GPU）" % (label, pid))
    r = wait_prompt(pid, timeout_s)
    files = collect_outputs(r["entry"], prefix, t0)
    dest = None
    if r["ok"] and files:
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / out_name
        shutil.copy2(files[0], dest)
        log("[%s] 成功 %.1fs -> %s" % (label, r["elapsed"], dest))
    else:
        log("[%s] 失败 %.1fs: %s（捕获输出 %d 个）" % (label, r["elapsed"], r["error"], len(files)))
    return {"status": "done" if (r["ok"] and dest) else "failed", "prompt_id": pid,
            "elapsed_s": round(r["elapsed"], 1),
            "comfy_output": str(files[0]) if files else None,
            "deliver": str(dest) if dest else None,
            "error": r["error"] if not r["ok"] else (None if dest else "no output file located")}


# ---------------- 状态 ----------------

def load_state(path):
    if Path(path).exists():
        try:
            return json.loads(Path(path).read_text("utf-8"))
        except ValueError:
            log("[state] %s 解析失败，重建" % path)
    return {"benchmark_id": "dgx_spark_video_opt_2026_12", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": {}}


def save_state(path, st):
    st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(st, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, path)


# ---------------- manifest ----------------

def load_manifest():
    if not MANIFEST.exists():
        die("找不到 manifest: %s" % MANIFEST)
    return json.loads(MANIFEST.read_text("utf-8"))


def select_shots(manifest, arg):
    shots = manifest["shots"]
    if not arg:
        return shots
    want = [s.strip().upper() for s in arg.split(",") if s.strip()]
    by = {s["code"].upper(): s for s in shots}
    missing = [w for w in want if w not in by]
    if missing:
        die("--shots 里有未知镜头: %s（可选 %s）" % (",".join(missing), ",".join(by)))
    return [by[w] for w in want]



def emit_templates(graphs, outdir):
    """把每阶段首个镜头的 API prompt 落盘，便于人工审阅（不提交 GPU）。"""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for g in graphs:
        m = re.search(r"decode=(\w+)", g["label"])
        tag = g["stage"] + (("_" + m.group(1)) if m else "")
        if tag in seen:
            continue
        seen.add(tag)
        p = out / ("wf_%s.json" % tag)
        p.write_text(json.dumps({"prompt": g["prompt"]}, ensure_ascii=False, indent=1), "utf-8")
        log("[emit] %s" % p)


def common_args(desc):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="只做 /object_info 校验，绝不 POST /prompt")
    ap.add_argument("--shots", default="", help="只跑部分镜头，如 S1,S3")
    ap.add_argument("--force", action="store_true", help="忽略 e*_state.json 里已完成记录，重跑")
    ap.add_argument("--strict-media", action="store_true", help="dry-run 时把 PENDING 的依赖产物也算 FAIL")
    ap.add_argument("--timeout", type=int, default=0, help="单任务超时秒数（默认按阶段）")
    ap.add_argument("--seed-offset", type=int, default=0, help="在 manifest seed 上加偏移")
    ap.add_argument("--emit-dir", default="", help="把本阶段首镜头的 API prompt 写成 wf_*.json 模板")
    return ap


WAN_UNET_HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
WAN_UNET_LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
WAN_INSTAREAL_HIGH = "Instareal_high.safetensors"
WAN_INSTAREAL_LOW = "Instareal_low.safetensors"
WAN_4STEP_HIGH = "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors"
WAN_4STEP_LOW = "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors"
WAN_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN_VAE = "wan_2.1_vae.safetensors"
INSTAREAL_STRENGTH = 0.85
FOURSTEP_STRENGTH = 1.0
NEG_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
              "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
              "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
STATE = BENCH / "e3_state.json"


def build(shot, args, mode):
    w, h, frames = args.width, args.height, args.frames
    if w % 16 or h % 16:
        die("Wan 宽高需为 16 的倍数，当前 %sx%s" % (w, h))
    if (frames - 1) % 4 or frames < 5:
        die("Wan 帧数需为 4n+1（如 81），当前 %s" % frames)
    seed = int(shot["seed"]) + args.seed_offset
    four = (mode == "4step")
    sub = "e3a" if four else "e3b"
    cfg = 1.0 if four else args.full_cfg
    total = 4 if four else args.full_steps
    half = 2 if four else total // 2
    high_lora = [("2", 0)]
    low_lora = [("6", 0)]
    p = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN_UNET_HIGH, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "lora_name": WAN_INSTAREAL_HIGH, "strength_model": INSTAREAL_STRENGTH}},
        "5": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN_UNET_LOW, "weight_dtype": "default"}},
        "6": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["5", 0], "lora_name": WAN_INSTAREAL_LOW, "strength_model": INSTAREAL_STRENGTH}},
        "9": {"class_type": "CLIPLoader", "inputs": {"clip_name": WAN_CLIP, "type": "wan", "device": "default"}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["9", 0], "text": shot["wan_prompt"]}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["9", 0], "text": NEG_PROMPT}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": WAN_VAE}},
        "13": {"class_type": "LoadImage", "inputs": {"image": "bench2026/%s_wan_anchor.png" % shot["code"]}},
        "14": {"class_type": "WanImageToVideo",
               "inputs": {"positive": ["10", 0], "negative": ["11", 0], "vae": ["12", 0],
                          "width": w, "height": h, "length": frames, "batch_size": 1,
                          "start_image": ["13", 0]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["12", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "fps": float(args.fps)}},
        "19": {"class_type": "SaveVideo",
               "inputs": {"video": ["18", 0],
                          "filename_prefix": "bench2026/%s/%s_wan22_%s" % (sub, shot["code"], mode),
                          "format": "auto", "codec": "auto"}},
    }
    if four:
        p["3"] = {"class_type": "LoraLoaderModelOnly",
                  "inputs": {"model": ["2", 0], "lora_name": WAN_4STEP_HIGH, "strength_model": FOURSTEP_STRENGTH}}
        p["7"] = {"class_type": "LoraLoaderModelOnly",
                  "inputs": {"model": ["6", 0], "lora_name": WAN_4STEP_LOW, "strength_model": FOURSTEP_STRENGTH}}
        high_lora = [("3", 0)]
        low_lora = [("7", 0)]
    p["4"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": high_lora[0], "shift": 5.0}}
    p["8"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": low_lora[0], "shift": 5.0}}
    p["15"] = {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["4", 0], "add_noise": "enable", "noise_seed": seed, "steps": total,
                          "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
                          "positive": ["14", 0], "negative": ["14", 1], "latent_image": ["14", 2],
                          "start_at_step": 0, "end_at_step": half, "return_with_leftover_noise": "enable"}}
    p["16"] = {"class_type": "KSamplerAdvanced",
               "inputs": {"model": ["8", 0], "add_noise": "disable", "noise_seed": seed, "steps": total,
                          "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
                          "positive": ["14", 0], "negative": ["14", 1], "latent_image": ["15", 0],
                          "start_at_step": half, "end_at_step": total, "return_with_leftover_noise": "disable"}}
    media = {("13", "image"): {"src": shot["anchor_png_abs"], "name": "%s_wan_anchor.png" % shot["code"]}}
    return {"label": "E3%s %s %s (%s)" % ("a" if four else "b", shot["code"], shot["id"], mode),
            "prompt": p, "media": media,
            "prefix": "bench2026/%s/%s_wan22_%s" % (sub, shot["code"], mode),
            "out_dir": OUTPUTS / sub, "out_name": "%s_wan22_%s.mp4" % (shot["code"], mode),
            "stage": sub, "shot": shot}


def main():
    global DRY
    ap = common_args(__doc__)
    ap.add_argument("--mode", choices=["4step", "full", "both"], default="4step")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--full-steps", type=int, default=20)
    ap.add_argument("--full-cfg", type=float, default=3.5)
    args = ap.parse_args()
    DRY = args.dry_run

    manifest = load_manifest()
    modes = ["4step", "full"] if args.mode == "both" else [args.mode]

    def shots_for(mode):
        if args.shots:
            return select_shots(manifest, args.shots)
        return select_shots(manifest, "S1,S3" if mode == "full" else "S1,S2,S3,S4")

    all_shots = {s["code"] for s in manifest["shots"]}
    if args.dry_run:
        oi = object_info()
        if "SaveVideo" not in oi:
            die("/object_info 不可用或内容异常，无法校验")
        graphs = []
        for mode in modes:
            graphs += [build(s, args, mode) for s in shots_for(mode)]
        reps = [validate_graph(g["label"], g["prompt"], oi, g["media"], args.strict_media) for g in graphs]
        log("manifest: %s | 模式: %s" % (MANIFEST, "+".join(modes)))
        for mode in modes:
            log("  %-6s 镜头 %s | %dx%d %d 帧 @%dfps | 总步数 %s | CFG %s | Instareal 0.85%s"
                % (mode, ",".join(s["code"] for s in shots_for(mode)), args.width, args.height, args.frames,
                   args.fps, 4 if mode == "4step" else args.full_steps,
                   1.0 if mode == "4step" else args.full_cfg,
                   " + lightx2v 4step LoRA 1.0" if mode == "4step" else "（无蒸馏 LoRA）"))
        if args.emit_dir:
            emit_templates(graphs, args.emit_dir)
        fails = print_report(reps, "DRY-RUN 校验报告（E3）")
        log("")
        log("dry-run 结束：POST /prompt 调用 0 次，GPU 未被占用。")
        sys.exit(0 if fails == 0 else 1)

    atexit.register(free_comfy)  # 任何退出路径都释放 ComfyUI 显存
    release_studio("bench2026 E3 开始前让出显存")
    st = load_state(STATE)
    for stage in ("e3a", "e3b"):
        st["stages"].setdefault(stage, {})
    log("=== E3 运行开始 %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))

    for mode in modes:
        stage = "e3a" if mode == "4step" else "e3b"
        for shot in shots_for(mode):
            code = shot["code"]
            prev = st["stages"][stage].get(code) or {}
            if prev.get("status") == "done" and prev.get("deliver") and Path(prev["deliver"]).exists() and not args.force:
                log("[%s %s] 已完成，跳过（--force 可重跑）" % (stage, code))
                continue
            g = build(shot, args, mode)
            g["prompt"]["13"]["inputs"]["image"] = stage_media(shot["anchor_png_abs"], "%s_wan_anchor.png" % code)
            res = execute("%s %s" % (stage, code), g["prompt"], g["prefix"], args.timeout or 3600,
                          g["out_dir"], g["out_name"])
            res.update({"stage": stage, "shot": code, "mode": mode,
                        "seed": int(shot["seed"]) + args.seed_offset,
                        "width": args.width, "height": args.height, "frames": args.frames, "fps": args.fps,
                        "steps": 4 if mode == "4step" else args.full_steps,
                        "cfg": 1.0 if mode == "4step" else args.full_cfg,
                        "instareal": INSTAREAL_STRENGTH,
                        "distill_lora": FOURSTEP_STRENGTH if mode == "4step" else None,
                        "done_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            st["stages"][stage][code] = res
            save_state(STATE, st)

    free_comfy()
    log("")
    for stage in ("e3a", "e3b"):
        for code, v in sorted(st["stages"][stage].items()):
            log("  %s %s: %s %.1fs %s" % (stage, code, v.get("status"), v.get("elapsed_s") or 0, v.get("deliver")))
    log("state -> %s" % STATE)


if __name__ == "__main__":
    main()
