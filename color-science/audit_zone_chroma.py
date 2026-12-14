#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_zone_chroma.py — 视频中段关键帧分区色度实测（纯 CPU）

对视频中段（默认 duration*0.5）抽单帧：
  - 整帧 ffmpeg signalstats 的 YAVG / UAVG / VAVG / SATAVG
    （U/V 为 YUV 有限量纲 16–240，128 = 中性色度）
  - Shadow(Y<0.25) / Midtone(0.25<=Y<=0.75) / Highlight(Y>0.75) 三区：
      平均 RGB、色相角 Hue°（HSV 圆周均值，仅统计 S>0.05 的像素）、
      平均饱和度 Sat（HSV S）、品红偏移指标 magenta=(R+B)/2-G（>0 偏品红）
  - Y 为显示域 Rec.709 亮度（0..1），与 build_film_luts.py 分区权重同源。

用法: audit_zone_chroma.py VIDEO [TIME] [JSON_OUT]
"""
import argparse
import json
import re
import subprocess

import numpy as np

SS_KEYS = ("YAVG", "UAVG", "VAVG", "SATAVG")


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_streams", "-show_format", path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffprobe failed: %s" % r.stderr.strip())
    return json.loads(r.stdout)


def frame_rgb(path, t, w, h):
    cmd = ["ffmpeg", "-v", "error", "-ss", "%.3f" % t, "-i", path,
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True)
    need = w * h * 3
    if len(r.stdout) < need:
        raise RuntimeError("frame grab too short: %d < %d (%s)"
                           % (len(r.stdout), need, r.stderr.decode(errors="ignore")[:200]))
    img = np.frombuffer(r.stdout[:need], np.uint8).reshape(h, w, 3)
    return img.astype(np.float64) / 255.0


def signalstats(path, t):
    cmd = ["ffmpeg", "-v", "info", "-ss", "%.3f" % t, "-i", path,
           "-frames:v", "1", "-vf", "signalstats,metadata=print",
           "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    vals = {}
    for m in re.finditer(r"lavfi\.signalstats\.([A-Z]+)=([-\d.]+)", r.stderr + r.stdout):
        vals[m.group(1)] = float(m.group(2))
    return vals


def hsv(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = img.max(-1)
    mn = img.min(-1)
    d = mx - mn
    safe = np.maximum(d, 1e-12)
    hue = np.zeros_like(mx)
    hue = np.where(mx == r, ((g - b) / safe) % 6.0, hue)
    hue = np.where(mx == g, (b - r) / safe + 2.0, hue)
    hue = np.where(mx == b, (r - g) / safe + 4.0, hue)
    hue = np.where(d <= 1e-9, 0.0, hue) * 60.0
    sat = np.where(mx > 1e-9, d / np.maximum(mx, 1e-12), 0.0)
    return hue, sat


def zone_stats(px):
    n = px.shape[0]
    if n == 0:
        return {"count": 0, "rgb": None, "hue": None, "hue_coh": None,
                "sat": None, "magenta": None}
    mr, mg, mb = (float(x) for x in px.mean(0))
    hue, sat = hsv(px)
    sel = sat > 0.05
    hm, coh = None, None
    if int(sel.sum()) > 10:
        ang = np.radians(hue[sel])
        s_, c_ = float(np.sin(ang).mean()), float(np.cos(ang).mean())
        hm = (float(np.degrees(np.arctan2(s_, c_))) + 360.0) % 360.0
        coh = float(np.hypot(s_, c_))
    return {
        "count": int(n),
        "rgb": [round(mr, 4), round(mg, 4), round(mb, 4)],
        "hue": None if hm is None else round(hm, 1),
        "hue_coh": None if coh is None else round(coh, 3),
        "sat": round(float(sat.mean()), 4),
        "magenta": round((mr + mb) / 2.0 - mg, 4),
    }


def main():
    ap = argparse.ArgumentParser(description="zone chroma audit of a mid-video frame")
    ap.add_argument("video")
    ap.add_argument("time", nargs="?", type=float, default=None)
    ap.add_argument("json_out", nargs="?", default=None)
    a = ap.parse_args()

    info = probe(a.video)
    vs = next(s for s in info["streams"] if s.get("codec_type") == "video")
    w, h = int(vs["width"]), int(vs["height"])
    dur = float(info.get("format", {}).get("duration") or vs.get("duration") or 2.0)
    t = a.time if a.time is not None else round(dur * 0.5, 3)

    img = frame_rgb(a.video, t, w, h)
    ss = signalstats(a.video, t)

    flat = img.reshape(-1, 3)
    Y = 0.2126 * flat[:, 0] + 0.7152 * flat[:, 1] + 0.0722 * flat[:, 2]
    zones = {
        "shadow": flat[Y < 0.25],
        "midtone": flat[(Y >= 0.25) & (Y <= 0.75)],
        "highlight": flat[Y > 0.75],
        "all": flat,
    }
    res = {
        "file": a.video,
        "t": t,
        "res": [w, h],
        "signalstats": {k: round(v, 2) for k, v in ss.items() if k in SS_KEYS},
        "zones": {k: zone_stats(v) for k, v in zones.items()},
    }

    print("== audit: %s @ t=%.3fs (%dx%d)" % (a.video, t, w, h))
    print("signalstats: " + "  ".join(
        "%s=%.2f" % (k, res["signalstats"][k]) for k in SS_KEYS if k in res["signalstats"]))
    print("%-10s %8s  %-22s %6s %6s %7s  %s"
          % ("zone", "count", "meanRGB", "Hue", "coh", "Sat", "magenta=(R+B)/2-G"))
    for k in ("shadow", "midtone", "highlight", "all"):
        z = res["zones"][k]
        rgb = ("%0.3f %0.3f %0.3f" % tuple(z["rgb"])) if z["rgb"] else "-"
        print("%-10s %8d  %-22s %6s %6s %7.3f  %+.4f"
              % (k, z["count"], rgb,
                 ("%.1f" % z["hue"]) if z["hue"] is not None else "-",
                 ("%.3f" % z["hue_coh"]) if z["hue_coh"] is not None else "-",
                 z["sat"] if z["sat"] is not None else float("nan"),
                 z["magenta"] if z["magenta"] is not None else float("nan")))

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        print("[json] %s" % a.json_out)


if __name__ == "__main__":
    main()
