#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_film_luts.py — 生成胶片风 3D LUT（.cube，33×33×33，默认输出 $LUTS_DIR，未设置时 ./luts）

管线（display-referred sRGB/Rec.709 输入域；内部 linear-light + OKLab）：
  1. 分区权重 shadow/midtone/highlight 由输入显示域亮度 Y(709) 决定，
     与 audit_zone_chroma.py 的 Y<0.25 / 0.25–0.75 / Y>0.75 分区阈值同源。
  2. 色调曲线（高光软压缩 shoulder）作用在线性亮度上，按比例缩放线性 RGB，
     色相严格不变；黑位抬升用加性无色（achromatic）底，天然无紫雾/绿雾。
  3. 色相定向旋转与品红钳制在 OKLab(a,b) 平面：
     - 品红→金琥珀：把红-品红扇区往 OKLab hue≈60°（金琥珀）拉并压其色度；
     - 冷阴影轻青：蓝-青扇区微拉向 ~230°，阴影色度软上限，防橄榄/青绿过冲；
     - 近黑消色：黑位抬升同时压掉极端阴影色度，保证黑位干净。
仅依赖标准库 + numpy。

用法: build_film_luts.py [--out-dir ./luts] [--size 33]（LUTS_DIR 环境变量可设默认输出目录）
"""
import argparse
import os
import sys

import numpy as np


# ---------- 编码域 <-> 线性域（sRGB/709 显示域近似） ----------
def enc_to_lin(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_enc(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


# ---------- OKLab (Bjorn Ottosson, linear sRGB) ----------
def lin_to_oklab(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, A, B], axis=-1)


def oklab_to_lin(lab):
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * A + 0.2158037573 * B
    m_ = L - 0.1055613458 * A - 0.0638541728 * B
    s_ = L - 0.0894841775 * A - 1.2914855480 * B
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = 4.0767416621 * l - 3.3079830021 * m + 0.2309699292 * s
    g = -1.2684380044 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.stack([r, g, b], axis=-1)


# ---------- 基础工具 ----------
def luma_lin(lin):
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def display_luma(rgb_enc):
    return 0.2126 * rgb_enc[..., 0] + 0.7152 * rgb_enc[..., 1] + 0.0722 * rgb_enc[..., 2]


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ok_hue(lab):
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    return (h + 360.0) % 360.0


def ok_chroma(lab):
    return np.hypot(lab[..., 1], lab[..., 2])


def hue_bump(h, center, width):
    """圆周距离上的余弦平滑扇区权重。"""
    d = np.abs(((h - center + 180.0) % 360.0) - 180.0)
    m = np.clip(1.0 - d / width, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * m)


def rotate(lab, center, width, target, max_deg, weight):
    """把 [center±width] 扇区的色相向 target 拉最多 max_deg（带权重）。"""
    weight = np.asarray(weight)
    if not np.any(weight > 1e-6):
        return lab
    h = ok_hue(lab)
    w = hue_bump(h, center, width) * weight
    d = ((target - h + 180.0) % 360.0) - 180.0
    step = np.sign(d) * np.minimum(np.abs(d), max_deg) * w
    ang = np.radians(step)
    ca, sa = np.cos(ang), np.sin(ang)
    a, b = lab[..., 1], lab[..., 2]
    out = lab.copy()
    out[..., 1] = ca * a - sa * b
    out[..., 2] = sa * a + ca * b
    return out


def chroma_band(lab, center, width, factor, weight):
    """[center±width] 扇区色度乘 factor（带权重）。"""
    if abs(factor - 1.0) < 1e-9:
        return lab
    weight = np.asarray(weight)
    if not np.any(weight > 1e-6):
        return lab
    h = ok_hue(lab)
    s = 1.0 + (factor - 1.0) * hue_bump(h, center, width) * weight
    out = lab.copy()
    out[..., 1] *= s
    out[..., 2] *= s
    return out


def tone_shoulder(lin, start, k):
    """高光软压缩（tanh 肩部）：线性域按亮度比例缩放 RGB，色相不变。"""
    yl = luma_lin(lin)
    yd = lin_to_enc(np.clip(yl, 0.0, 1.0))
    s = smoothstep(start, 1.0, yd)
    tail = 1.0 - start
    comp = start + tail * np.tanh(k * np.clip((yd - start) / tail, 0.0, None)) / np.tanh(k)
    yd2 = yd * (1.0 - s) + comp * s
    yl2 = enc_to_lin(np.clip(yd2, 0.0, 1.0))
    ratio = np.where(yl > 1e-6, yl2 / np.maximum(yl, 1e-12), yl2)
    return lin * ratio[..., None]


def clean_lift(lin, yd_ref, lift, lift_end):
    """干净黑位抬升：加性无色底（随输入亮度衰减到 lift_end），无紫雾。"""
    add_lin = enc_to_lin(np.clip(lift * (1.0 - smoothstep(0.0, lift_end, yd_ref)) ** 2.2, 0.0, 1.0))
    return lin + add_lin[..., None]


def zone_weights(rgb_enc):
    """shadow/midtone/highlight 权重（显示域 Y，与审计脚本分区同源）。"""
    yd = display_luma(rgb_enc)
    w_hi = smoothstep(0.55, 0.85, yd)
    w_lo = 1.0 - smoothstep(0.12, 0.40, yd)
    w_mid = np.clip(1.0 - w_hi - w_lo, 0.0, 1.0)
    return w_lo, w_mid, w_hi


def common_tone(rgb_enc, p):
    """shoulder + 干净黑位 + 近黑消色，返回 OKLab。"""
    lin = enc_to_lin(rgb_enc)
    yd_ref = display_luma(rgb_enc)
    lin = tone_shoulder(lin, p["shoulder_start"], p["shoulder_k"])
    lin = clean_lift(lin, yd_ref, p["lift"], p["lift_end"])
    lin = np.clip(lin, 0.0, None)
    lab = lin_to_oklab(lin)
    # 近黑消色：极端阴影色度压掉，保证黑位干净
    yd_now = lin_to_enc(np.clip(luma_lin(lin), 0.0, 1.0))
    kill = 1.0 - p["black_kill"] * (1.0 - smoothstep(0.0, p["black_kill_end"], yd_now))
    lab[..., 1] *= kill
    lab[..., 2] *= kill
    return lab


def finish_sat(lab, w_lo, w_mid, w_hi, sat_lo, sat_mid, sat_hi, cap_lo=None):
    """分区饱和度 + 阴影色度软上限（上限只按 shadow 权重生效）。"""
    if cap_lo is not None:
        a, b = lab[..., 1], lab[..., 2]
        c = np.hypot(a, b)
        over = c > cap_lo
        scale = np.where(over, (cap_lo + (c - cap_lo) * 0.35) / np.maximum(c, 1e-12), 1.0)
        s = 1.0 + (scale - 1.0) * w_lo
        lab[..., 1] *= s
        lab[..., 2] *= s
    sat = sat_lo * w_lo + sat_mid * w_mid + sat_hi * w_hi
    lab[..., 1] *= sat
    lab[..., 2] *= sat
    return lab


# ---------- 三个 LUT 的定义 ----------
def lut_neutral(rgb_enc):
    """kodak_2383_neutral：通用写实胶片。
    柔化高光 rolloff、干净黑位抬升无紫雾、高光微暖带品红钳制、
    冷阴影轻青但有饱和度上限。"""
    p = dict(shoulder_start=0.72, shoulder_k=1.35,
             lift=0.016, lift_end=0.28,
             black_kill=0.55, black_kill_end=0.10)
    w_lo, w_mid, w_hi = zone_weights(rgb_enc)
    lab = common_tone(rgb_enc, p)
    # 高光微暖 + 品红钳制：红/品红扇区拉向金琥珀(≈60°)并压色度
    lab = rotate(lab, 350, 55, 60, 30, 0.45 * w_hi)
    lab = rotate(lab, 22, 32, 60, 22, 0.45 * w_hi)
    lab = chroma_band(lab, 350, 60, 0.90, w_hi * 0.8)
    # 冷阴影轻青：蓝-青扇区微拉向 230°（避开 120–160 橄榄/青绿过冲）
    lab = rotate(lab, 205, 85, 230, 8, 0.35 * w_lo)
    # 分区饱和度 + 阴影色度软上限
    lab = finish_sat(lab, w_lo, w_mid, w_hi, 0.92, 1.04, 1.02, cap_lo=0.055)
    return oklab_to_lin(lab)


def lut_warm_safe(rgb_enc):
    """kodak_2383_warm_safe：暖光特化（烛光/日光束/壁炉）。
    暖高光中的红品红分量压回金琥珀色；中灰肤色由 midtone 权重天然保持中性
    （暖色旋转只在 highlight 区生效）；阴影端不做青绿加推并加防护。"""
    p = dict(shoulder_start=0.70, shoulder_k=1.50,
             lift=0.016, lift_end=0.28,
             black_kill=0.60, black_kill_end=0.12)
    w_lo, w_mid, w_hi = zone_weights(rgb_enc)
    lab = common_tone(rgb_enc, p)
    # 品红→金琥珀（强），红→金（中）
    lab = rotate(lab, 350, 55, 62, 45, 0.85 * w_hi)
    lab = rotate(lab, 25, 35, 62, 32, 0.55 * w_hi)
    lab = chroma_band(lab, 350, 65, 0.85, w_hi)
    lab = chroma_band(lab, 62, 40, 1.06, w_hi)
    # 防阴影青绿过冲：现有绿-青-橄榄内容拉向蓝青 235°（负向离开橄榄区）
    lab = rotate(lab, 160, 45, 235, 12, 0.40 * w_lo)
    # 分区饱和度：中灰/肤色 1.00（中性），暖高光轻提，阴影压
    lab = finish_sat(lab, w_lo, w_mid, w_hi, 0.90, 1.00, 1.06, cap_lo=0.050)
    return oklab_to_lin(lab)


def lut_night(rgb_enc):
    """vision3_500t_night：夜景与混合实景光特化。
    钨丝灯光晕高光保暖（肩部更松，保光晕）、深阴影干净微冷不发紫
    （紫品红扇区拉回蓝 + 近黑强消色）。"""
    p = dict(shoulder_start=0.78, shoulder_k=1.10,
             lift=0.012, lift_end=0.24,
             black_kill=0.70, black_kill_end=0.14)
    w_lo, w_mid, w_hi = zone_weights(rgb_enc)
    lab = common_tone(rgb_enc, p)
    # 钨丝灯光晕：暖扇区拉向琥珀 55°，暖高光轻提饱和
    lab = rotate(lab, 350, 50, 55, 25, 0.55 * w_hi)
    lab = rotate(lab, 25, 35, 55, 18, 0.45 * w_hi)
    lab = chroma_band(lab, 55, 45, 1.08, w_hi)
    # 深阴影干净微冷：拉向 245°（蓝），防紫：紫品红扇区往蓝 268 拉 + 去饱和
    lab = rotate(lab, 240, 90, 245, 10, 0.50 * w_lo)
    lab = rotate(lab, 320, 45, 268, 12, 0.60 * w_lo)
    lab = chroma_band(lab, 320, 45, 0.85, 0.8 * w_lo)
    # 夜景整体轻压饱和
    lab = finish_sat(lab, w_lo, w_mid, w_hi, 0.85, 0.97, 1.02, cap_lo=0.045)
    return oklab_to_lin(lab)


# ---------- 网格与 .cube 写出 ----------
def build_grid(n):
    vals = np.linspace(0.0, 1.0, n)
    B, G, R = np.meshgrid(vals, vals, vals, indexing="ij")
    # C 序展开: R 最快 -> 符合 .cube 规范（红最快、绿次之、蓝最慢）
    return np.stack([R, G, B], axis=-1).reshape(-1, 3)


def apply(fn, rgb_enc):
    lin_out = fn(rgb_enc)
    return np.clip(lin_to_enc(np.clip(lin_out, 0.0, None)), 0.0, 1.0)


def write_cube(path, title, rgb_out, n):
    with open(path, "w", encoding="utf-8") as f:
        f.write('TITLE "%s"\n' % title)
        f.write("LUT_3D_SIZE %d\n" % n)
        f.write("DOMAIN_MIN 0.0 0.0 0.0\n")
        f.write("DOMAIN_MAX 1.0 1.0 1.0\n")
        for row in rgb_out:
            f.write("%.6f %.6f %.6f\n" % (row[0], row[1], row[2]))


# ---------- 自检 ----------
def self_check(name, fn):
    tests = [
        ("black",      np.array([0.00, 0.00, 0.00])),
        ("white",      np.array([1.00, 1.00, 1.00])),
        ("gray50",     np.array([0.50, 0.50, 0.50])),
        ("warm_hi",    np.array([1.00, 0.78, 0.60])),   # 暖光底片高光（烛光/日光束肤色高光）
        ("magenta_hi", np.array([0.90, 0.38, 0.86])),   # 品红漂移高光
        ("skin_mid",   np.array([0.72, 0.52, 0.42])),   # 中灰肤色
        ("cool_sh",    np.array([0.05, 0.08, 0.12])),   # 冷阴影
        ("olive_sh",   np.array([0.07, 0.09, 0.05])),   # 橄榄阴影（易塌色区）
    ]
    arr = np.stack([t[1] for t in tests])
    out = apply(fn, arr)
    lin_in, lin_out = enc_to_lin(arr), enc_to_lin(out)
    lab_in, lab_out = lin_to_oklab(lin_in), lin_to_oklab(lin_out)
    h_in, h_out = ok_hue(lab_in), ok_hue(lab_out)
    c_in, c_out = ok_chroma(lab_in), ok_chroma(lab_out)
    mag_in = (arr[:, 0] + arr[:, 2]) / 2 - arr[:, 1]
    mag_out = (out[:, 0] + out[:, 2]) / 2 - out[:, 1]
    print("[check] %s" % name)
    for i, (key, _) in enumerate(tests):
        print("  %-11s in=(%.2f,%.2f,%.2f) out=(%.3f,%.3f,%.3f) hue %6.1f->%6.1f "
              "chroma %.4f->%.4f magenta %+.3f->%+.3f"
              % (key, arr[i][0], arr[i][1], arr[i][2], out[i][0], out[i][1], out[i][2],
                 h_in[i], h_out[i], c_in[i], c_out[i], mag_in[i], mag_out[i]))


def main():
    ap = argparse.ArgumentParser(description="build filmic 3D LUTs (.cube)")
    ap.add_argument("--out-dir", default=os.environ.get("LUTS_DIR", "./luts"))
    ap.add_argument("--size", type=int, default=33)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    specs = [
        ("kodak_2383_neutral.cube",
         "Kodak 2383 neutral filmic (zone-weighted OKLab, magenta-clamped warm highlights)",
         lut_neutral),
        ("kodak_2383_warm_safe.cube",
         "Kodak 2383 warm-safe (candle/sunbeam: magenta pulled to gold-amber, neutral mids)",
         lut_warm_safe),
        ("vision3_500t_night.cube",
         "Vision3 500T night filmic (tungsten-warm bloom, clean slightly-cool shadows)",
         lut_night),
    ]
    grid = build_grid(args.size)
    for fname, title, fn in specs:
        out = apply(fn, grid)
        path = os.path.join(args.out_dir, fname)
        write_cube(path, title, out, args.size)
        print("[written] %s (%d points)" % (path, out.shape[0]))
        self_check(fname, fn)
        g = out.reshape(args.size, args.size, args.size, 3)
        d = max(np.abs(np.diff(g, axis=2)).max(),
                np.abs(np.diff(g, axis=1)).max(),
                np.abs(np.diff(g, axis=0)).max())
        print("  grid max neighbor delta: %.4f" % d)
    print("[done] %d LUT(s) in %s" % (len(specs), args.out_dir))


if __name__ == "__main__":
    main()
