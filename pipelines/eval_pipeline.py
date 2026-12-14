#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_pipeline.py — 阶段 3A-4 统一基准后期与评测汇总（纯 CPU）

对 manifest.json（B0_fh20 / B1_fh20_t8）与 e1..e5_state.json（如已存在）
中已完成的引擎输出做端到端处理：

  1) ffprobe 技术遥测（分辨率/fps/时长/码率/音轨/采样率/文件大小）
     + state elapsed_s → sec_per_vid_sec
  2) film_finish_lut.sh 按 recommended_lut 生成 1080p 3D LUT 胶片成片
     （grain=0.12 hal=0.08，音频直通）→ eval/graded/<engine>_<shot>.mp4
  3) audit_zone_chroma.py 对 RAW 与 LUT 成片做分区色度审计 → eval/audits/
  4) RAW 与 LUT 各抽 3 帧（t=1.0s / mid / end-0.5s）→ eval/frames/
  5) PIL 生成 sheet_<shot>_mid.png（同镜头跨引擎 LUT 中段帧网格）
     与 strip_<engine>_<shot>.png（单引擎三帧时序条）→ eval/sheets/
  6) eval/summary.json + eval/summary.md

幂等：eval/.processed.json 记录已处理条目（按输入路径+大小），命中即跳过。
"""
import argparse
import json
import os
import subprocess
import sys
import time

BASE = os.environ.get("BENCH_DIR", "./bench2026")      # manifest / state / eval 根目录
MANIFEST = os.path.join(BASE, "manifest.json")
EVAL_DIR = os.path.join(BASE, "eval")
GRADED_DIR = os.path.join(EVAL_DIR, "graded")
FRAMES_DIR = os.path.join(EVAL_DIR, "frames")
SHEETS_DIR = os.path.join(EVAL_DIR, "sheets")
AUDITS_DIR = os.path.join(EVAL_DIR, "audits")
LEDGER = os.path.join(EVAL_DIR, ".processed.json")

_HERE = os.path.dirname(os.path.abspath(__file__))
FILM_FINISH = os.environ.get("FILM_FINISH_LUT", os.path.join(_HERE, "..", "color-science", "film_finish_lut.sh"))
AUDIT_SCRIPT = os.environ.get("AUDIT_ZONE_CHROMA", os.path.join(_HERE, "..", "color-science", "audit_zone_chroma.py"))
VENV_PY = sys.executable  # audit 用当前解释器执行

GRAIN = "0.12"
HAL = "0.08"

# 各 state 文件中预期的引擎名（用于把 state 内记录映射到引擎标签）
STATE_ENGINES = {
    "e1_state.json": ["E1_fh20_lora", "E1_fh8_lora"],
    "e2_state.json": ["E2a_h3_dense8", "E2b_h3_dense8_ltx3"],
    "e3_state.json": ["E3a_wan22_4step", "E3b_wan22_20step"],
    "e4_state.json": ["E4_ltx25_native"],
    "e5_state.json": ["E5_mmh3_2step", "E5_mmh3_4step"],
}
# 引擎名 → 常见判别 token（小写）；无 state 样本时的启发式后备
ENGINE_TOKENS = {
    "E1_fh20_lora": ["fh20"],
    "E1_fh8_lora": ["fh8"],
    "E2a_h3_dense8": ["dense8"],
    "E2b_h3_dense8_ltx3": ["ltx3"],
    "E3a_wan22_4step": ["4step"],
    "E3b_wan22_20step": ["20step", "wan22_full"],
    "E4_ltx25_native": ["native", "ltx25"],
    "E5_mmh3_2step": ["2step"],
    "E5_mmh3_4step": ["4step"],
}

VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv")


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# ---------------------------------------------------------------- telemetry
def ffprobe(path):
    r = run(["ffprobe", "-v", "error", "-print_format", "json",
             "-show_streams", "-show_format", path])
    if r.returncode != 0:
        raise RuntimeError("ffprobe %s failed: %s" % (path, r.stderr.strip()[:300]))
    return json.loads(r.stdout)


def telemetry(path):
    info = ffprobe(path)
    vs = next((s for s in info.get("streams", [])
               if s.get("codec_type") == "video"), None)
    if vs is None:
        raise RuntimeError("no video stream: %s" % path)
    auds = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    fmt = info.get("format", {})

    def fnum(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    fps = None
    for field in ("avg_frame_rate", "r_frame_rate"):
        fr = vs.get(field)
        if fr and fr not in ("0/0", "N/A"):
            try:
                n, d = fr.split("/")
                if float(d) > 0:
                    fps = round(float(n) / float(d), 3)
                    break
            except (ValueError, ZeroDivisionError):
                pass
    dur = fnum(fmt.get("duration")) or fnum(vs.get("duration"))
    br = fnum(fmt.get("bit_rate")) or fnum(vs.get("bit_rate"))
    size = fnum(fmt.get("size")) or os.path.getsize(path)
    return {
        "path": path,
        "size_bytes": int(size),
        "width": int(vs["width"]),
        "height": int(vs["height"]),
        "fps": fps,
        "duration_s": round(dur, 3) if dur is not None else None,
        "bitrate_kbps": round(br / 1000.0, 1) if br else None,
        "has_audio": bool(auds),
        "audio_sample_rate": int(auds[0]["sample_rate"]) if auds else None,
        "audio_codec": auds[0].get("codec_name") if auds else None,
        "vcodec": vs.get("codec_name"),
        "pix_fmt": vs.get("pix_fmt"),
    }


# ---------------------------------------------------------------- discovery
def discover(manifest):
    """返回 [{engine, shot_code, shot_id, video, elapsed_s, lut}]"""
    entries = []
    shots = manifest["shots"]

    def shot_of(text):
        for s in shots:
            if s["code"] == text or s["id"] == text:
                return s
            if s["code"] in text or s["id"] in text:
                return s
        return None

    for s in shots:
        for eng, key, ekey in (
            ("B0_fh20", "baseline_b0_fh20_abs", "baseline_b0_elapsed_s"),
            ("B1_fh20_t8", "baseline_b1_t8_abs", "baseline_b1_elapsed_s"),
        ):
            p = s.get(key)
            if not p:
                continue
            entries.append({
                "engine": eng, "shot_code": s["code"], "shot_id": s["id"],
                "video": p, "elapsed_s": s.get(ekey),
                "lut": s.get("recommended_lut"),
            })

    for fname, engines in STATE_ENGINES.items():
        spath = os.path.join(BASE, fname)
        if not os.path.exists(spath):
            log("state 缺失，跳过: %s" % fname)
            continue
        try:
            with open(spath, encoding="utf-8") as f:
                state = json.load(f)
        except Exception as e:
            log("state 解析失败 %s: %s" % (fname, e))
            continue
        found = {}

        def walk(node, keys):
            if isinstance(node, dict):
                text = " ".join(str(k) for k in keys)
                vids = [v for v in node.values()
                        if isinstance(v, str) and v.lower().endswith(VIDEO_EXT)]
                for v in node.values():          # e1_state 等把视频放进 outputs 列表
                    if isinstance(v, (list, tuple)):
                        vids += [x for x in v
                                 if isinstance(x, str) and x.lower().endswith(VIDEO_EXT)]
                if vids:
                    text = text + " " + " ".join(
                        str(v) for v in node.values() if isinstance(v, str))
                    sh = shot_of(text)
                    if sh is not None:
                        eng = None
                        low = text.lower()
                        for cand in engines:
                            toks = ENGINE_TOKENS.get(cand, [])
                            if cand.lower() in low or any(t in low for t in toks):
                                eng = cand
                                break
                        elapsed = None
                        for k, v in node.items():
                            kl = str(k).lower()
                            if "elapsed" not in kl:
                                continue
                            try:
                                val = float(v)
                            except (TypeError, ValueError):
                                continue
                            # 精确的 elapsed_s 优先；elapsed_wall_s 等旁值仅在缺失时兜底
                            if kl == "elapsed_s" or elapsed is None:
                                elapsed = val
                        if eng and (sh["code"], eng) not in found:
                            found[(sh["code"], eng)] = {
                                "engine": eng, "shot_code": sh["code"],
                                "shot_id": sh["id"], "video": vids[0],
                                "elapsed_s": elapsed,
                                "lut": sh.get("recommended_lut"),
                                "source": fname,
                            }
                            log("state %s 发现: %s %s -> %s"
                                % (fname, eng, sh["code"], vids[0]))
                for k, v in node.items():
                    walk(v, keys + [str(k)])
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    walk(v, keys)

        walk(state, [])
        entries.extend(found.values())

    # E3 有声版优先入库：e3_foley_state.json 已完成 with_audio 的条目覆盖无声输入，
    # 并携带 foley elapsed_s（补音耗时）进入遥测。
    foley_state_path = os.path.join(BASE, "e3_foley_state.json")
    if os.path.exists(foley_state_path):
        try:
            with open(foley_state_path, encoding="utf-8") as f:
                foley_state = json.load(f)
            foley_jobs = foley_state.get("jobs", {}) if isinstance(foley_state, dict) else {}
        except Exception as err:
            log("e3_foley_state.json 解析失败，忽略: %s" % err)
            foley_jobs = {}
        for ent in entries:
            if not str(ent["engine"]).startswith("E3"):
                continue
            rec = foley_jobs.get("%s|%s" % (ent["engine"], ent["shot_code"])) or {}
            with_audio = rec.get("with_audio")
            if rec.get("status") == "done" and with_audio and os.path.exists(with_audio):
                log("E3 有声版优先: %s %s -> %s (foley %.1fs)"
                    % (ent["engine"], ent["shot_code"], with_audio, rec.get("elapsed_s") or 0))
                ent["video"] = with_audio
                ent["foley_elapsed_s"] = rec.get("elapsed_s")

    return entries


# ---------------------------------------------------------------- processing
def load_ledger():
    if os.path.exists(LEDGER):
        try:
            with open(LEDGER, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_ledger(ledger):
    os.makedirs(EVAL_DIR, exist_ok=True)
    tmp = LEDGER + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=1, ensure_ascii=False)
    os.replace(tmp, LEDGER)


def key_of(e):
    return "%s|%s" % (e["engine"], e["shot_code"])


def extract_frame(video, t, out_png):
    r = run(["ffmpeg", "-y", "-v", "error", "-ss", "%.3f" % t, "-i", video,
             "-frames:v", "1", out_png])
    if r.returncode != 0:
        raise RuntimeError("frame %s@%.2f failed: %s" % (video, t, r.stderr[:300]))


def audit(video, t, out_json):
    r = run([VENV_PY, AUDIT_SCRIPT, video, "%.3f" % t, out_json])
    if r.returncode != 0:
        raise RuntimeError("audit %s failed: %s" % (video, r.stderr[:300]))
    with open(out_json, encoding="utf-8") as f:
        return json.load(f)


def process_entry(e, ledger):
    key = key_of(e)
    st = os.stat(e["video"])
    sig = "%s:%d" % (e["video"], st.st_size)
    rec = ledger.get(key)
    graded = os.path.join(GRADED_DIR, "%s_%s.mp4" % (e["engine"], e["shot_code"]))
    if rec and rec.get("sig") == sig and os.path.exists(graded):
        log("跳过（幂等命中）: %s" % key)
        return None

    log("处理 %s (%s)" % (key, e["video"]))
    raw = telemetry(e["video"])
    elapsed = e["elapsed_s"]
    sec_per = round(elapsed / raw["duration_s"], 2) \
        if elapsed and raw["duration_s"] else None

    os.makedirs(GRADED_DIR, exist_ok=True)
    t0 = time.time()
    r = run(["bash", FILM_FINISH, e["video"], graded, e["lut"], GRAIN, HAL])
    if r.returncode != 0:
        raise RuntimeError("film_finish_lut %s failed: %s" % (key, r.stderr[:400]))
    log("LUT 成片完成 %s（%.1fs）: %s" % (key, time.time() - t0, graded))

    lut_tel = telemetry(graded)
    gstat = os.stat(graded)
    graded_out = {
        "path": graded,
        "size_bytes": gstat.st_size,
        "width": lut_tel["width"], "height": lut_tel["height"],
        "fps": lut_tel["fps"], "duration_s": lut_tel["duration_s"],
        "bitrate_kbps": lut_tel["bitrate_kbps"],
        "has_audio": lut_tel["has_audio"],
        "audio_sample_rate": lut_tel["audio_sample_rate"],
        "audio_codec": lut_tel["audio_codec"],
    }

    # 分区色度审计：RAW 与 LUT 同一 t（中段），保证逐项可比
    mid_t = round((raw["duration_s"] or 2.0) * 0.5, 3)
    audit_raw = audit(e["video"], mid_t,
                      os.path.join(AUDITS_DIR, "%s_%s_raw.json" % (e["engine"], e["shot_code"])))
    audit_lut = audit(graded, mid_t,
                      os.path.join(AUDITS_DIR, "%s_%s_lut.json" % (e["engine"], e["shot_code"])))
    log("分区色度审计完成 %s" % key)

    # 三帧抽取：t=1.0 / mid / end-0.5（RAW 与 LUT 各一套）
    dur = raw["duration_s"] or 2.0
    ts = {"t1.0": 1.0, "mid": round(dur * 0.5, 3), "end-0.5": round(max(dur - 0.5, 0.0), 3)}
    frames = {"raw": {}, "lut": {}}
    for tag, t in ts.items():
        for variant, src in (("raw", e["video"]), ("lut", graded)):
            fn = os.path.join(FRAMES_DIR, "%s_%s_%s_%s.png"
                              % (e["engine"], e["shot_code"], variant, tag))
            extract_frame(src, min(t, max(dur - 0.05, 0.0)), fn)
            frames[variant][tag] = {"t": t, "path": fn}
    log("三帧抽取完成 %s" % key)

    out = {
        "engine": e["engine"], "shot_code": e["shot_code"], "shot_id": e["shot_id"],
        "lut": e["lut"], "grain": GRAIN, "hal": HAL,
        "raw": dict(raw, elapsed_s=elapsed, sec_per_vid_sec=sec_per,
                    foley_elapsed_s=e.get("foley_elapsed_s"),
                    source_state=os.path.basename(e.get("source", "manifest.json"))
                    if e.get("source") else "manifest.json"),
        "graded": graded_out,
        "audit_raw": audit_raw, "audit_lut": audit_lut,
        "frames": frames,
        "film_finish_elapsed_s": round(time.time() - t0, 1),
    }
    ledger[key] = {"sig": sig, "graded": graded,
                   "lut": e["lut"], "processed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_ledger(ledger)
    return out


# ---------------------------------------------------------------- sheets
def load_font(size):
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        try:
            from PIL import ImageFont
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    from PIL import ImageFont
    return ImageFont.load_default(size=size)


def label_cell(img, lines, bar_h=None):
    """顶部加深色标签条并写字，返回新图；条高按行数自适应"""
    from PIL import Image, ImageDraw
    if bar_h is None:
        bar_h = 8 + 24 * len(lines)
    w, h = img.size
    out = Image.new("RGB", (w, h + bar_h), (16, 16, 20))
    out.paste(img, (0, bar_h))
    d = ImageDraw.Draw(out)
    font = load_font(19)
    step = max(bar_h // max(len(lines), 1), 22)
    y = max((bar_h - step * len(lines)) // 2, 2)
    for ln in lines:
        d.text((8, y), ln, fill=(235, 235, 235), font=font)
        y += step
    return out


def fit(img, max_w, max_h):
    from PIL import Image
    w, h = img.size
    sc = min(max_w / w, max_h / h, 1.0)
    return img.resize((int(w * sc), int(h * sc)), Image.LANCZOS)


def make_sheet_shot(entries_by_shot, results_by_key):
    """sheet_<shot>_mid.png — 该镜头全部引擎的 LUT 中段帧网格"""
    from PIL import Image, ImageDraw
    made = []
    for code, ents in entries_by_shot.items():
        cells = []
        for e in ents:
            res = results_by_key.get(key_of(e))
            if not res:
                continue
            mid_path = res["frames"]["lut"]["mid"]["path"]
            if not os.path.exists(mid_path):
                continue
            img = Image.open(mid_path).convert("RGB")
            img = fit(img, 960, 540)
            raw = res["raw"]
            lines = [
                "%s · %s" % (res["engine"], code),
                "elapsed %s s · sec/s %s" % (
                    raw["elapsed_s"] if raw["elapsed_s"] is not None else "-",
                    raw["sec_per_vid_sec"] if raw["sec_per_vid_sec"] is not None else "-"),
                "%dx%d · 音轨 %s%s" % (raw["width"], raw["height"],
                                       "有" if raw["has_audio"] else "无",
                                       " %dHz" % raw["audio_sample_rate"] if raw["audio_sample_rate"] else ""),
            ]
            cells.append(label_cell(img, lines))
        if not cells:
            continue
        cw = max(c.width for c in cells)
        ch = max(c.height for c in cells)
        cols = 2 if len(cells) > 2 else len(cells)
        rows = (len(cells) + cols - 1) // cols
        pad = 8
        sheet = Image.new("RGB", (cols * cw + pad * (cols + 1),
                                  rows * ch + pad * (rows + 1) + 36), (10, 10, 12))
        d = ImageDraw.Draw(sheet)
        d.text((pad + 4, 6), "SHEET %s · LUT mid frame · 跨引擎对比（3D LUT film_finish, grain=0.12 hal=0.08）"
               % code, fill=(255, 210, 120), font=load_font(22))
        for i, c in enumerate(cells):
            r_, c_ = divmod(i, cols)
            sheet.paste(c, (pad + c_ * (cw + pad), 36 + pad + r_ * (ch + pad)))
        out = os.path.join(SHEETS_DIR, "sheet_%s_mid.png" % code)
        sheet.save(out)
        made.append(out)
        log("对比板完成: %s（%d 格）" % (out, len(cells)))
    return made


def make_strip(results_by_key):
    """strip_<engine>_<shot>.png — 单引擎三帧时序条（LUT 成片）"""
    from PIL import Image, ImageDraw
    made = []
    for key, res in results_by_key.items():
        cells = []
        for tag in ("t1.0", "mid", "end-0.5"):
            f = res["frames"]["lut"].get(tag)
            if not f or not os.path.exists(f["path"]):
                continue
            img = fit(Image.open(f["path"]).convert("RGB"), 720, 405)
            cells.append(label_cell(img, ["%s · %s · t=%.2fs"
                                          % (res["engine"], res["shot_code"], f["t"])], bar_h=38))
        if len(cells) < 3:
            log("strip 帧不足，跳过: %s" % key)
            continue
        cw, ch = cells[0].width, cells[0].height
        pad = 6
        strip = Image.new("RGB", (len(cells) * cw + pad * (len(cells) + 1),
                                  ch + pad * 2 + 30), (10, 10, 12))
        d = ImageDraw.Draw(strip)
        d.text((pad + 2, 4), "STRIP %s %s · LUT 时序条 1.0s / mid / end-0.5s（检查运动连贯、闪烁、漂移、微物理）"
               % (res["engine"], res["shot_code"]), fill=(255, 210, 120), font=load_font(20))
        for i, c in enumerate(cells):
            strip.paste(c, (pad + i * (cw + pad), 30 + pad))
        out = os.path.join(SHEETS_DIR, "strip_%s_%s.png" % (res["engine"], res["shot_code"]))
        strip.save(out)
        made.append(out)
    log("时序条完成: %d 张" % len(made))
    return made


# ---------------------------------------------------------------- summary
def zone_brief(a):
    z = a.get("zones", {})
    hi = z.get("highlight", {}) or {}
    sh = z.get("shadow", {}) or {}
    mi = z.get("midtone", {}) or {}
    ss = a.get("signalstats", {})
    return {
        "t": a.get("t"),
        "UAVG": ss.get("UAVG"), "VAVG": ss.get("VAVG"),
        "highlight_magenta": hi.get("magenta"),
        "shadow_hue": sh.get("hue"), "shadow_sat": sh.get("sat"),
        "midtone_sat": mi.get("sat"),
    }


def build_summary(results, sheets):
    entries = []
    for r in results:
        entries.append({
            "engine": r["engine"], "shot_code": r["shot_code"], "shot_id": r["shot_id"],
            "lut": r["lut"], "grain": r["grain"], "hal": r["hal"],
            "raw": r["raw"], "graded": r["graded"],
            "audit_raw": zone_brief(r["audit_raw"]),
            "audit_lut": zone_brief(r["audit_lut"]),
            "frames": r["frames"],
            "film_finish_elapsed_s": r["film_finish_elapsed_s"],
        })
    shots = {}
    for r in results:
        shots.setdefault(r["shot_code"], {})[r["engine"]] = {
            "graded": r["graded"]["path"],
            "sheet_mid": os.path.join(SHEETS_DIR, "sheet_%s_mid.png" % r["shot_code"]),
            "strip": os.path.join(SHEETS_DIR, "strip_%s_%s.png" % (r["engine"], r["shot_code"])),
        }
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "benchmark_id": "dgx_spark_video_opt_2026_12",
        "pipeline": "eval_pipeline.py (3D LUT film_finish + zone chroma audit, 纯 CPU)",
        "n_entries": len(results),
        "n_sheets": len(sheets),
        "entries": entries,
        "shots": shots,
    }


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def fmt(x, nd=2, dash="-"):
    if x is None:
        return dash
    if isinstance(x, float):
        return "%.*f" % (nd, x)
    return str(x)


def build_md(summary, results):
    L = []
    L.append("# 基准后期与评测汇总（eval_pipeline.py）")
    L.append("")
    L.append("- 生成时间: %s" % summary["generated_at"])
    L.append("- 条目数: %d（B0_fh20 / B1_fh20_t8 + 各 state 引擎，若已落盘）" % summary["n_entries"])
    L.append("- 后期链: film_finish_lut.sh（lanczos→1080p → tetrahedral 3D LUT → 高光 halation(≤0.08) → 35mm 颗粒 0.12 → libx264 crf18，音频直通）")
    L.append("- 审计: audit_zone_chroma.py（中段帧，RAW 与 LUT 同 t 对照）")
    L.append("")
    L.append("## 技术遥测")
    rows = []
    for r in results:
        raw, g = r["raw"], r["graded"]
        rows.append([r["engine"], r["shot_code"],
                     "%dx%d" % (raw["width"], raw["height"]),
                     fmt(raw["fps"]), fmt(raw["duration_s"]),
                     fmt(raw["bitrate_kbps"], 1),
                     "有(%sHz)" % raw["audio_sample_rate"] if raw["has_audio"] else "无",
                     "%.1fMB" % (raw["size_bytes"] / 1048576.0),
                     fmt(raw["elapsed_s"], 0), fmt(raw["sec_per_vid_sec"]),
                     fmt(raw.get("foley_elapsed_s"), 1),
                     os.path.basename(r["lut"]).replace(".cube", "")])
    L.append(md_table(["引擎", "镜头", "分辨率", "fps", "时长s", "码率kbps",
                       "原生音轨", "大小MB", "elapsed_s", "sec/vid_sec", "补音s", "LUT"], rows))
    L.append("")
    L.append("### 调色成片（1080p graded）")
    rows = []
    for r in results:
        g = r["graded"]
        rows.append([r["engine"], r["shot_code"],
                     os.path.basename(g["path"]),
                     fmt(g["bitrate_kbps"], 1),
                     "有" if g["has_audio"] else "无",
                     "%.1fMB" % (g["size_bytes"] / 1048576.0),
                     fmt(r["film_finish_elapsed_s"], 1)])
    L.append(md_table(["引擎", "镜头", "graded 文件", "码率kbps", "音轨", "大小MB", "后期耗时s"], rows))
    L.append("")
    L.append("## 分区色度（RAW → LUT，中段帧）")
    rows = []
    for r in results:
        a0, a1 = zone_brief(r["audit_raw"]), zone_brief(r["audit_lut"])

        def pair(k, nd=2):
            v0, v1 = a0.get(k), a1.get(k)
            if v0 is None or v1 is None:
                return "%s → %s" % (fmt(v0), fmt(v1))
            return "%.*f → %.*f (%+.2f)" % (nd, v0, nd, v1, v1 - v0)
        rows.append([r["engine"], r["shot_code"], fmt(a0["t"]),
                     pair("UAVG"), pair("VAVG"),
                     pair("highlight_magenta", 4),
                     pair("shadow_hue", 1), pair("shadow_sat", 3),
                     pair("midtone_sat", 3)])
    L.append(md_table(["引擎", "镜头", "t", "UAVG", "VAVG", "高光品红",
                       "阴影Hue°", "阴影Sat", "中灰Sat"], rows))
    L.append("")
    L.append("## 对比板与时序条")
    L.append("")
    by_shot = {}
    for r in results:
        by_shot.setdefault(r["shot_code"], []).append(r)
    for code, ents in sorted(by_shot.items()):
        L.append("### %s" % code)
        L.append("")
        L.append("- 跨引擎对比板: `eval/sheets/sheet_%s_mid.png`" % code)
        for r in ents:
            L.append("- %s 时序条: `eval/sheets/strip_%s_%s.png`" % (r["engine"], r["engine"], code))
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（调试用）")
    args = ap.parse_args()

    for d in (EVAL_DIR, GRADED_DIR, FRAMES_DIR, SHEETS_DIR, AUDITS_DIR):
        os.makedirs(d, exist_ok=True)

    with open(MANIFEST, encoding="utf-8") as f:
        manifest = json.load(f)
    entries = discover(manifest)
    if args.limit:
        entries = entries[:args.limit]
    log("共发现 %d 条待检条目" % len(entries))

    ledger = load_ledger()
    results, errors = [], []
    for e in entries:
        if not os.path.exists(e["video"]):
            log("警告：输入缺失，跳过 %s %s: %s" % (e["engine"], e["shot_code"], e["video"]))
            errors.append((key_of(e), "input missing"))
            continue
        try:
            res = process_entry(e, ledger)
            if res:
                results.append(res)
            else:
                # 幂等命中：从 graded 现场重建元数据
                graded = os.path.join(GRADED_DIR, "%s_%s.mp4" % (e["engine"], e["shot_code"]))
                raw = telemetry(e["video"])
                gtel = telemetry(graded)
                elapsed = e["elapsed_s"]
                dur = raw["duration_s"] or 2.0
                ts = {"t1.0": 1.0, "mid": round(dur * 0.5, 3),
                      "end-0.5": round(max(dur - 0.5, 0.0), 3)}
                frames = {"raw": {}, "lut": {}}
                for tag, t in ts.items():
                    for variant in ("raw", "lut"):
                        fn = os.path.join(FRAMES_DIR, "%s_%s_%s_%s.png"
                                          % (e["engine"], e["shot_code"], variant, tag))
                        frames[variant][tag] = {"t": t, "path": fn}
                with open(os.path.join(AUDITS_DIR, "%s_%s_raw.json" % (e["engine"], e["shot_code"])), encoding="utf-8") as f:
                    a_raw = json.load(f)
                with open(os.path.join(AUDITS_DIR, "%s_%s_lut.json" % (e["engine"], e["shot_code"])), encoding="utf-8") as f:
                    a_lut = json.load(f)
                results.append({
                    "engine": e["engine"], "shot_code": e["shot_code"],
                    "shot_id": e["shot_id"], "lut": e["lut"],
                    "grain": GRAIN, "hal": HAL,
                    "raw": dict(raw, elapsed_s=elapsed,
                                sec_per_vid_sec=round(elapsed / dur, 2) if elapsed else None,
                                foley_elapsed_s=e.get("foley_elapsed_s")),
                    "graded": {"path": graded, "size_bytes": os.path.getsize(graded),
                               "width": gtel["width"], "height": gtel["height"],
                               "fps": gtel["fps"], "duration_s": gtel["duration_s"],
                               "bitrate_kbps": gtel["bitrate_kbps"],
                               "has_audio": gtel["has_audio"],
                               "audio_sample_rate": gtel["audio_sample_rate"],
                               "audio_codec": gtel["audio_codec"]},
                    "audit_raw": a_raw, "audit_lut": a_lut,
                    "frames": frames, "film_finish_elapsed_s": None,
                })
        except Exception as ex:
            log("错误 %s: %s" % (key_of(e), ex))
            errors.append((key_of(e), str(ex)))

    # audit brief 统一在 build_md 内即时计算，无需补齐

    results_by_key = {key_of({k: r for k, r in
                     [("engine", r["engine"]), ("shot_code", r["shot_code"])]}): r
                     for r in results}

    entries_by_shot = {}
    for r in results:
        entries_by_shot.setdefault(r["shot_code"], []).append(
            {"engine": r["engine"], "shot_code": r["shot_code"]})

    sheets = make_sheet_shot(entries_by_shot, results_by_key)
    strips = make_strip(results_by_key)

    summary = build_summary(results, sheets + strips)
    with open(os.path.join(EVAL_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    with open(os.path.join(EVAL_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write(build_md(summary, results))

    log("完成: %d 条处理，%d 张 sheet，%d 张 strip，%d 个错误"
        % (len(results), len(sheets), len(strips), len(errors)))
    for k, msg in errors:
        log("  ERROR %s: %s" % (k, msg))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
