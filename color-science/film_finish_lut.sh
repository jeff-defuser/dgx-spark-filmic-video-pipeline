#!/usr/bin/env bash
# film_finish_lut.sh — 3D LUT 胶片成片链（纯 CPU）
#
# 流程:
#   1) lanczos 放大到 1920x1080
#   2) tetrahedral 插值 3D LUT（.cube）
#   3) 高光区 halation：仅对 >0.78 亮部（curves 门限 GATE）提亮，gblur 扩散后
#      做暖橙光晕（对角 tint），screen 混合，不透明度 <= 0.08（按规范钳制）
#      —— 只作用于亮部，不做全画面泛红
#   4) post-upscale 35mm 时间颗粒 noise=alls=GRAIN:allf=t+u
#   5) libx264 -crf 18，音频直通
#
# 用法: film_finish_lut.sh IN OUT LUT_CUBE [grain=0.12] [hal=0.08]
set -euo pipefail

usage() { echo "usage: $0 IN OUT LUT_CUBE [grain=0.12] [hal=0.08]" >&2; exit 2; }
[ $# -ge 3 ] && [ $# -le 5 ] || usage

IN=$1; OUT=$2; LUT=$3
GRAIN=${4:-0.12}
HAL=${5:-0.08}

[ -f "$IN" ]  || { echo "ERROR: input not found: $IN" >&2; exit 1; }
[ -f "$LUT" ] || { echo "ERROR: LUT not found: $LUT" >&2; exit 1; }

# halation 不透明度按规范钳制在 [0, 0.08]
HAL=$(awk -v h="$HAL" 'BEGIN { x = h + 0; if (x < 0) x = 0; if (x > 0.08) x = 0.08; printf "%.4f", x }')
GATE=0.78   # 高光门限（编码域 0..1）
SIGMA=14    # 光晕扩散半径（1080p）

ffmpeg -y -hide_banner -loglevel error -i "$IN" \
  -filter_complex "[0:v]scale=1920:1080:flags=lanczos,lut3d=file=${LUT}:interp=tetrahedral,format=gbrp,split=2[base][hs];[hs]curves=all='0/0 ${GATE}/0 1/1',gblur=sigma=${SIGMA},colorchannelmixer=rr=1.15:rg=0:rb=0:gr=0:gg=0.98:gb=0:br=0:bg=0:bb=0.60[halo];[base][halo]blend=all_mode=screen:all_opacity=${HAL}[b1];[b1]format=yuv420p,noise=alls=${GRAIN}:allf=t+u[v]" \
  -map "[v]" -map "0:a?" \
  -c:v libx264 -preset medium -crf 18 -movflags +faststart \
  -c:a copy \
  "$OUT"
echo "done: $OUT $(stat -c%s "$OUT") bytes (lut=$(basename "$LUT") grain=${GRAIN} hal=${HAL})"
