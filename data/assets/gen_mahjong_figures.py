#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成《麻将规则.md》的统一风格配图（SVG）。

用法::

    uv run python assets/gen_mahjong_figures.py

所有配图共用同一套牌面绘制函数与配色（纸色背景 + 白底青边牌面），
修改本文件后重新运行即可整体统一更新。

所有牌面直接使用项目根目录 `麻将牌/一万.png`、`一饼.png`、`一条.png`、
`东风.png` … 等图片（降采样后 base64 内嵌，保证 SVG 作为 <img> 加载时
不会因为外部资源被拦截而丢图）；缺图时退回矢量绘制。
"""

from __future__ import annotations

import base64
import math
import struct
import zlib
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
TILE_DIR = OUT_DIR.parent / "麻将牌"

# --------------------------------------------------------------- 视觉常量
TILE_W, TILE_H = 46, 56
GAP = 6
PAD = 28
BODY_Y = 68
BLOCK_H = 100

FONT = "'KaiTi','STKaiti','Kaiti SC','Noto Serif SC','SimSun',serif"

INK = "#3a3226"
RED = "#b3261e"
BLUE = "#1f4e79"
GREEN = "#1d7a4c"
GOLD = "#a9781f"
MUTED = "#7d725e"
TILE_BG = "#fffdf7"
TILE_EDGE = "#c9bda2"
TILE_SHADOW = "#ddd0b6"
PAPER = "#faf7f0"
BORDER = "#e6dbc6"

# 牌面：白底圆角 + 青色描边（扁平风格，对齐参考图）
TILE_FACE = "#ffffff"
TILE_BORDER = "#2f9a9a"
TILE_INK = "#203020"
TILE_INSET = 0.9  # 牌面描边内缩，位图牌与矢量牌共用同一尺寸
PIP_BLUE = "#2b5fa8"
PIP_RED = "#c8402f"
PIP_GREEN = "#2f8f57"


NUM_CN = "一二三四五六七八九"

# 饼 / 条 的位图缓存（文件 -> data URI）
_PNG_CACHE: dict[str, str] = {}
# 当前图里已引用过的位图牌 [(id, 文件名)]，用 <defs> + <use> 避免重复内嵌
_USED_IMAGES: list[tuple[str, str]] = []


def _load_rgba(path: Path) -> tuple[int, int, bytearray]:
    """极简 PNG 解码（8bit RGBA、非隔行）。"""
    data = path.read_bytes()
    pos, idat, w, h = 8, b"", 0, 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        if tag == b"IHDR":
            w, h = struct.unpack(">II", data[pos + 8:pos + 16])
        elif tag == b"IDAT":
            idat += data[pos + 8:pos + 8 + length]
        elif tag == b"IEND":
            break
        pos += 12 + length
    raw = zlib.decompress(idat)
    bpp, stride = 4, w * 4
    out = bytearray(w * h * bpp)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        f = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        p += stride
        if f == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif f == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif f == 3:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                q = a + b - c
                pa, pb, pc = abs(q - a), abs(q - b), abs(q - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return w, h, out


def _shrink(w, h, px, f=2):
    """按 f×f 块取均值降采样。"""
    w2, h2 = w // f, h // f
    out = bytearray(w2 * h2 * 4)
    n = f * f
    for y in range(h2):
        for x in range(w2):
            r = g = b = a = 0
            for dy in range(f):
                base = ((y * f + dy) * w + x * f) * 4
                for dx in range(f):
                    i = base + dx * 4
                    r += px[i]
                    g += px[i + 1]
                    b += px[i + 2]
                    a += px[i + 3]
            o = (y * w2 + x) * 4
            out[o] = r // n
            out[o + 1] = g // n
            out[o + 2] = b // n
            out[o + 3] = a // n
    return w2, h2, out


def _encode_png(w, h, px) -> bytes:
    """极简 PNG 编码（8bit RGBA，filter=None）。"""
    stride = w * 4
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(px[y * stride:(y + 1) * stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))


def png_href(name: str) -> str | None:
    """读 麻将牌/<name>.png，降采样后转成 data URI；文件不存在时返回 None。"""
    if name in _PNG_CACHE:
        return _PNG_CACHE[name] or None
    path = TILE_DIR / f"{name}.png"
    if not path.exists():
        print(f"  [提示] 缺少 {path.name}，该牌符号改用矢量绘制")
        _PNG_CACHE[name] = ""
        return None
    w, h, px = _load_rgba(path)
    if w > 120:
        w, h, px = _shrink(w, h, px, 2)
    uri = "data:image/png;base64," + base64.b64encode(_encode_png(w, h, px)).decode("ascii")
    _PNG_CACHE[name] = uri
    return uri


# --------------------------------------------------------------- 文本工具
def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=13, fill=INK, weight="400", anchor="start"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" '
        f'dominant-baseline="central">{_esc(s)}</text>'
    )


def text_width(s: str, size: float) -> float:
    """粗略估算文本宽度：中文按 1 em，ASCII 按 0.56 em。"""
    w = 0.0
    for ch in s:
        w += size if ord(ch) > 0x2E7F else size * 0.56
    return w


# --------------------------------------------------------------- 牌面绘制
DOT_LAYOUT = {
    1: [(0, 0)],
    2: [(0, -1), (0, 1)],
    3: [(-1, -1), (0, 0), (1, 1)],
    4: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
    5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
    6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)],
    7: [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)],
    8: [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)],
    9: [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)],
}

# 筒子的点色搭配（依照参考图的红蓝绿配色）
DOT_COLORS = {
    2: [PIP_BLUE, PIP_GREEN],
    3: [PIP_RED, PIP_GREEN, PIP_BLUE],
    4: [PIP_BLUE, PIP_GREEN, PIP_RED, PIP_GREEN],
    5: [PIP_BLUE, PIP_GREEN, PIP_RED, PIP_BLUE, PIP_GREEN],
    6: [PIP_RED, PIP_GREEN, PIP_RED, PIP_GREEN, PIP_RED, PIP_GREEN],
    7: [PIP_GREEN, PIP_RED, PIP_GREEN, PIP_GREEN, PIP_RED, PIP_GREEN, PIP_RED],
    8: [PIP_BLUE] * 8,
    9: [PIP_RED, PIP_GREEN, PIP_RED, PIP_GREEN, PIP_RED, PIP_GREEN, PIP_RED, PIP_GREEN, PIP_RED],
}

# 条子的排布（每行的棒数）与配色：一条为雀鸟，五条中间为红色，九条三行分三色
STICK_SPEC = {
    2: [2],
    3: [2, 1],
    4: [2, 2],
    5: [2, 1, 2],
    6: [3, 3],
    7: [1, 3, 3],
    8: [4, 4],
    9: [3, 3, 3],
}
STICK_COLORS = {
    2: [PIP_GREEN, PIP_GREEN],
    3: [PIP_GREEN, PIP_GREEN, PIP_GREEN],
    4: [PIP_GREEN] * 4,
    5: [PIP_GREEN, PIP_GREEN, PIP_RED, PIP_GREEN, PIP_GREEN],
    6: [PIP_GREEN] * 6,
    7: [PIP_RED] + [PIP_GREEN] * 6,
    8: [PIP_GREEN] * 8,
    9: [PIP_RED] * 3 + [PIP_GREEN] * 6,
}

HONOR_FILE = {"东": "东风", "南": "南风", "西": "西风", "北": "北风",
              "中": "红中", "发": "发财", "白": "白板"}
HONOR_GLYPH = {"东": "東", "南": "南", "西": "西", "北": "北", "中": "中", "发": "發", "白": "白"}
HONOR_COLOR = {
    "东": PIP_BLUE, "南": PIP_BLUE, "西": PIP_BLUE, "北": PIP_BLUE,
    "中": PIP_RED, "发": PIP_GREEN,
}


def _frame(x, y):
    """白底圆角牌 + 青色描边。"""
    return (
        f'<rect x="{x + 0.9:.1f}" y="{y + 0.9:.1f}" width="{TILE_W - 1.8:.1f}" '
        f'height="{TILE_H - 1.8:.1f}" rx="7" fill="{TILE_FACE}" '
        f'stroke="{TILE_BORDER}" stroke-width="1.8"/>'
    )


def _ring(px, py, r, color, dot=2.6, gap=2.7):
    """用圆头虚线画一圈圆点。"""
    return (
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="none" stroke="{color}" '
        f'stroke-width="{dot}" stroke-dasharray="0.1 {gap}" stroke-linecap="round"/>'
    )


def _pip(px, py, color, r=4.6):
    """筒子：同心圆（仅在有图片缺失时作为矢量回退）。"""
    return (
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}"/>'
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r * 0.6:.1f}" fill="{TILE_FACE}"/>'
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r * 0.36:.1f}" fill="{color}"/>'
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r * 0.15:.1f}" fill="{TILE_INK}"/>'
    )


def _dots(cx, cy, n):
    if n == 1:
        return (
            _ring(cx, cy, 9.2, PIP_GREEN, dot=2.6, gap=3.1)
            + _ring(cx, cy, 4.9, PIP_RED, dot=2.4, gap=2.5)
            + f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.7" fill="{PIP_RED}"/>'
        )
    colors = DOT_COLORS[n]
    return "".join(
        _pip(cx + ux * 10.8, cy + uy * 11.6, colors[i])
        for i, (ux, uy) in enumerate(DOT_LAYOUT[n])
    )


def _rows(counts, sx=9.4, sy=16.4):
    """按行排布的相对坐标（每行自动居中）。"""
    pos = []
    nrows = len(counts)
    for r, k in enumerate(counts):
        for c in range(k):
            pos.append(((c - (k - 1) / 2) * sx, (r - (nrows - 1) / 2) * sy))
    return pos


def _sparrow(cx, cy):
    """一条：仙鹤造型（绿身、红翅、蓝尾）。"""
    return (
        f'<g transform="translate({cx:.1f} {cy:.1f})">'
        f'<path d="M-6 6 L-16 14 L-4 12 Z" fill="{PIP_BLUE}"/>'
        f'<ellipse cx="-1" cy="4" rx="8" ry="6.2" transform="rotate(-16 -1 4)" fill="{PIP_GREEN}"/>'
        f'<path d="M-7 1 C-2 -2 3 1 2 5 C-1 6 -6 4 -7 1 Z" fill="{PIP_RED}"/>'
        f'<path d="M5 0 C8 -5 8 -10 6 -13" fill="none" stroke="{PIP_GREEN}" stroke-width="3" '
        f'stroke-linecap="round"/>'
        f'<circle cx="6.2" cy="-13" r="3" fill="{PIP_GREEN}"/>'
        f'<path d="M9 -13.5 L14 -12 L9 -10 Z" fill="{PIP_RED}"/>'
        f'<circle cx="7" cy="-13.6" r="0.9" fill="{TILE_INK}"/>'
        f'<path d="M-2 9 L-2 15 M2 9 L3 15" stroke="{PIP_RED}" stroke-width="1.4" '
        f'stroke-linecap="round"/>'
        f'</g>'
    )


def _stick(px, py, color, h=15.0):
    """条子：细长竹棒，中间留一道白缝表示竹节。"""
    return (
        f'<rect x="{px - 2.1:.1f}" y="{py - h / 2:.1f}" width="4.2" height="{h:.1f}" '
        f'rx="2.1" fill="{color}"/>'
        f'<rect x="{px - 2.1:.1f}" y="{py - 0.7:.1f}" width="4.2" height="1.4" fill="{TILE_FACE}"/>'
    )


def _chevron(px, py, color):
    """八条：折线造型。"""
    return (
        f'<path d="M{px - 5.2:.1f} {py + 5.4:.1f} L{px - 2.6:.1f} {py - 5.4:.1f} '
        f'L{px:.1f} {py + 1.4:.1f} L{px + 2.6:.1f} {py - 5.4:.1f} '
        f'L{px + 5.2:.1f} {py + 5.4:.1f}" fill="none" stroke="{color}" stroke-width="2.6" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _sticks(cx, cy, n):
    if n == 1:
        return _sparrow(cx, cy)
    if n == 8:
        return "".join(_chevron(cx + dx, cy, PIP_GREEN) for dx in (-8.0, 8.0))
    colors = STICK_COLORS[n]
    return "".join(
        _stick(cx + dx, cy + dy, colors[i])
        for i, (dx, dy) in enumerate(_rows(STICK_SPEC[n]))
    )


def _honor(cx, cy, ch):
    if ch == "白":
        return (
            f'<rect x="{cx - 12:.1f}" y="{cy - 15:.1f}" width="24" height="30" rx="3" '
            f'fill="none" stroke="{PIP_BLUE}" stroke-width="2"/>'
            f'<rect x="{cx - 8:.1f}" y="{cy - 11:.1f}" width="16" height="22" rx="2" '
            f'fill="none" stroke="{PIP_BLUE}" stroke-width="1.3"/>'
        )
    return text(cx, cy, HONOR_GLYPH[ch], 27, HONOR_COLOR.get(ch, INK), "700", "middle")


def _image_ref(name: str) -> str:
    """返回（必要时登记）该牌的 <use> id。"""
    for ref, n in _USED_IMAGES:
        if n == name:
            return ref
    ref = f"t{len(_USED_IMAGES) + 1}"
    _USED_IMAGES.append((ref, name))
    return ref


def tile(x, y, spec):
    """spec: ("m"|"p"|"s", 1-9) 或 ("z", "东南西北中发白")。

    所有牌面优先使用 麻将牌/ 下的图片；缺图时退回矢量绘制。
    """
    kind, val = spec
    if kind == "z":
        name = HONOR_FILE[val]
    else:
        name = f"{NUM_CN[val - 1]}{ {'m': '万', 'p': '饼', 's': '条'}[kind] }"
    if png_href(name):
        ref = _image_ref(name)
        return (
            f'<g transform="translate({x:.1f} {y:.1f})">'
            f'<use href="#{ref}" clip-path="url(#tileclip)"/>'
            f'<rect x="{TILE_INSET}" y="{TILE_INSET}" width="{TILE_W - 2 * TILE_INSET:.1f}" '
            f'height="{TILE_H - 2 * TILE_INSET:.1f}" rx="7" fill="none" '
            f'stroke="{TILE_BORDER}" stroke-width="1.8"/></g>'
        )
    cx, cy = x + TILE_W / 2, y + TILE_H / 2
    parts = [_frame(x, y)]
    if kind == "m":
        parts.append(text(cx, cy - 11, NUM_CN[val - 1], 16, PIP_BLUE, "700", "middle"))
        parts.append(text(cx, cy + 11, "萬", 21, PIP_RED, "700", "middle"))
    elif kind == "p":
        parts.append(_dots(cx, cy, val))
    elif kind == "s":
        parts.append(_sticks(cx, cy, val))
    elif kind == "z":
        parts.append(_honor(cx, cy, val))
    else:  # pragma: no cover - 防御性分支
        raise ValueError(f"未知牌面: {spec}")
    return "".join(parts)


def tiles(x, y, specs):
    parts = []
    cx = x
    for spec in specs:
        if spec is None:  # 分组间隔
            cx += GAP + 12
            continue
        parts.append(tile(cx, y, spec))
        cx += TILE_W + GAP
    return "".join(parts)


def tiles_width(specs):
    n = sum(1 for s in specs if s is not None)
    if n == 0:
        return 0.0
    extra = sum(1 for s in specs if s is None) * (GAP + 12)
    return n * TILE_W + (n - 1) * GAP + extra


def series(kind, start, end):
    return [(kind, i) for i in range(start, end + 1)]


# --------------------------------------------------------------- 图形骨架
def save_svg(filename, width, height, title, body, defs=""):
    doc = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="{_esc(title)}">'
        f"<defs>{defs}</defs>"
        f'<rect x="0.5" y="0.5" width="{width - 1:.0f}" height="{height - 1:.0f}" rx="16" '
        f'fill="{PAPER}" stroke="{BORDER}"/>'
        f'<rect x="{PAD - 15}" y="{PAD - 3}" width="4" height="20" rx="2" fill="{RED}"/>'
        + text(PAD, PAD + 7, title, 17, INK, "700")
        + body
        + "</svg>"
    )
    (OUT_DIR / filename).write_text(doc, encoding="utf-8")
    print(f"  写入 {filename}  ({width:.0f}x{height:.0f})")


def tile_block(x, y, label, specs, note=""):
    parts = [text(x, y + 9, label, 13.5, INK, "600")]
    if note:
        parts.append(text(x + text_width(label, 13.5) + 12, y + 9, note, 12.5, MUTED))
    parts.append(tiles(x, y + 24, specs))
    return "".join(parts)


def tile_figure(filename, title, blocks, min_width=420):
    width = min_width
    for label, specs, note in blocks:
        head = text_width(label, 13.5) + (12 + text_width(note, 12.5) if note else 0)
        width = max(width, PAD * 2 + max(tiles_width(specs), head))
    height = BODY_Y + len(blocks) * BLOCK_H + 2
    _USED_IMAGES.clear()
    body = "".join(
        tile_block(PAD, BODY_Y + i * BLOCK_H, label, specs, note)
        for i, (label, specs, note) in enumerate(blocks)
    )
    clip = (
        f'<clipPath id="tileclip"><rect x="{TILE_INSET}" y="{TILE_INSET}" '
        f'width="{TILE_W - 2 * TILE_INSET:.1f}" height="{TILE_H - 2 * TILE_INSET:.1f}" rx="7"/>'
        f'</clipPath>'
    )
    defs = clip + "".join(
        f'<image id="{ref}" x="{TILE_INSET}" y="{TILE_INSET}" '
        f'width="{TILE_W - 2 * TILE_INSET:.1f}" height="{TILE_H - 2 * TILE_INSET:.1f}" '
        f'preserveAspectRatio="none" href="{png_href(name)}"/>'
        for ref, name in _USED_IMAGES
    )
    save_svg(filename, width, height, title, body, defs)


# --------------------------------------------------------------- 卡片图
def card(x, y, w, h, accent, header, badge, lines):
    parts = [
        f'<rect x="{x + 1.5:.1f}" y="{y + 2.5:.1f}" width="{w}" height="{h}" rx="10" fill="{TILE_SHADOW}"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="10" fill="{TILE_BG}" '
        f'stroke="{TILE_EDGE}" stroke-width="1.2"/>',
        f'<rect x="{x + 14:.1f}" y="{y:.1f}" width="{w - 28}" height="4" rx="2" fill="{accent}"/>',
        text(x + 16, y + 30, header, 14.5, INK, "700"),
    ]
    if badge:
        bw = text_width(badge, 13) + 18
        parts.append(
            f'<rect x="{x + w - bw - 14:.1f}" y="{y + 19:.1f}" width="{bw:.1f}" height="21" '
            f'rx="10.5" fill="{accent}" opacity="0.13"/>'
        )
        parts.append(text(x + w - 14 - bw / 2, y + 30, badge, 13, accent, "700", "middle"))
    for i, line in enumerate(lines):
        parts.append(text(x + 16, y + 56 + i * 19.5, line, 12.5, MUTED))
    return "".join(parts)


def card_figure(filename, title, cards, cols=2, card_w=290, card_h=102):
    rows = math.ceil(len(cards) / cols)
    width = PAD * 2 + cols * card_w + (cols - 1) * 16
    height = BODY_Y + rows * (card_h + 16) - 16 + 18
    body = []
    for i, (header, badge, accent, lines) in enumerate(cards):
        r, c = divmod(i, cols)
        body.append(
            card(PAD + c * (card_w + 16), BODY_Y + r * (card_h + 16), card_w, card_h, accent, header, badge, lines)
        )
    save_svg(filename, width, height, title, "".join(body))


# --------------------------------------------------------------- 图 1 图例
def build_legend():
    tile_figure(
        "fig-01-legend.svg",
        "牌面图例：万 / 筒 / 条 / 风牌 / 三元牌",
        [
            ("万子", series("m", 1, 9), "一萬 ～ 九萬"),
            ("筒子", series("p", 1, 9), "一筒 ～ 九筒"),
            ("条子", series("s", 1, 9), "一条 ～ 九条"),
            ("风牌", [("z", c) for c in "东南西北"], "东 南 西 北"),
            ("三元牌", [("z", c) for c in "中发白"], "中 发 白"),
        ],
    )


# --------------------------------------------------------------- 图 2 基础
def build_base():
    tile_figure(
        "fig-02-base.svg",
        "基础牌型：顺子 · 刻子 · 将 · 杠",
        [
            (
                "顺子",
                series("m", 1, 3) + [None] + series("p", 4, 6) + [None] + series("s", 7, 9),
                "每组 +2（吃进的 +1）",
            ),
            (
                "刻子",
                [("m", 5)] * 3 + [None] + [("z", "东")] * 3 + [None] + [("z", "中")] * 3,
                "普通 +2（碰 +1）· 风牌 +3（碰 +2）· 三元 +4（碰 +3）",
            ),
            ("将", [("z", "东"), ("z", "东"), None, ("z", "中"), ("z", "中")], "普通 +1 · 风牌 +2 · 三元 +3（均参与 ×3）"),
            ("杠", [("m", 5)] * 4, "暗杠在刻子上再 +1，明杠不加分"),
        ],
    )


# --------------------------------------------------------------- 图 3 顺子类加分
def build_bonus_runs():
    tile_figure(
        "fig-03-bonus-runs.svg",
        "加分牌型（一）：顺子相关",
        [
            ("三色同顺", series("m", 1, 3) + [None] + series("p", 1, 3) + [None] + series("s", 1, 3), "+5"),
            ("一条龙", series("m", 1, 9), "+5：同花色 123 456 789"),
            ("花龙", series("m", 1, 3) + [None] + series("p", 4, 6) + [None] + series("s", 7, 9), "+5：三色各一段"),
            ("一般高", series("m", 1, 3) + [None] + series("m", 1, 3), "+5：两组完全相同的顺子"),
            (
                "二般高",
                series("m", 1, 3) + series("m", 1, 3) + [None] + series("p", 4, 6) + series("p", 4, 6),
                "+10：分别有两组完全相同的顺子（与一般高不叠加）",
            ),
        ],
    )


# --------------------------------------------------------------- 图 4 刻子/花色类加分
def build_bonus_sets():
    seven_pairs = (
        [("m", 1)] * 2 + [("p", 3)] * 2 + [("s", 5)] * 2 + [("z", "东")] * 2
        + [("z", "中")] * 2 + [("z", "发")] * 2 + [("z", "白")] * 2
    )
    tile_figure(
        "fig-04-bonus-sets.svg",
        "加分牌型（二）：刻子与花色",
        [
            (
                "三色同刻",
                [("m", 1)] * 3 + [None] + [("p", 1)] * 3 + [None] + [("s", 1)] * 3,
                "+10",
            ),
            (
                "混一色",
                series("m", 1, 3) + series("m", 4, 6) + series("m", 7, 9)
                + [None] + [("z", "东")] * 3 + [None] + [("z", "中")] * 2,
                "+10：一种花色 + 风牌 / 三元牌",
            ),
            (
                "清一色",
                series("m", 1, 3) + series("m", 4, 6) + series("m", 7, 9)
                + [None] + [("m", 9)] * 3 + [None] + [("m", 5)] * 2,
                "+20：只有一种花色",
            ),
            (
                "纯全带幺",
                series("m", 1, 3) + series("m", 7, 9) + [None]
                + [("p", 1)] * 3 + [("p", 9)] * 3 + [None] + [("m", 9)] * 2,
                "+10：所有面子与将牌都带 1 或 9",
            ),
            ("七对子", seven_pairs, "+20：七种不同的对子（不叠加一般高 / 二般高）"),
        ],
    )


# --------------------------------------------------------------- 图 5 特殊牌型（一）
def build_special_a():
    kokushi = (
        [("m", 1), ("m", 9), ("p", 1), ("p", 9), ("s", 1), ("s", 9)]
        + [("z", c) for c in "东南西北中发白"]
        + [None, ("z", "中")]
    )
    all_green = (
        [("s", 2), ("s", 3), ("s", 4)] * 2 + [("s", 6)] * 3 + [("s", 8)] * 3 + [("z", "发")] * 2
    )
    twin_dragons = (
        [("m", 1)] * 2 + [("m", 2)] * 2 + [("m", 3)] * 2 + [None]
        + [("m", 5)] * 2 + [None]
        + [("m", 7)] * 2 + [("m", 8)] * 2 + [("m", 9)] * 2
    )
    nine_gates = (
        [("m", 1)] * 3 + series("m", 2, 8) + [("m", 9)] * 3 + [None, ("m", 1)]
    )
    tile_figure(
        "fig-05-special-a.svg",
        "特殊牌型（一）",
        [
            ("国士无双", kokushi, "50 分：十三幺 + 任意一张"),
            ("绿一色", all_green, "50 分：全部由 2·3·4·6·8 条与发财组成"),
            ("一色双龙会", twin_dragons, "60 分：同花色 112233 55 778899"),
            ("九莲宝灯", nine_gates, "60 分：同花色 1112345678999 + 任意一张（不得吃碰杠）"),
        ],
    )


# --------------------------------------------------------------- 图 6 特殊牌型（二）
def build_special_b():
    seven_stars = [x for c in "东南西北中发白" for x in [("z", c)] * 2]
    four_alike = series("m", 1, 3) * 4 + [None, ("m", 5)] * 1 + [("m", 5)]
    eighteen = (
        [("m", 1)] * 4 + [("m", 9)] * 4 + [None] + [("p", 1)] * 4 + [("p", 9)] * 4 + [None, ("z", "东"), ("z", "东")]
    )
    winds = [("z", "东")] * 3 + [("z", "南")] * 3 + [("z", "西")] * 3 + [("z", "北")] * 3
    tile_figure(
        "fig-06-special-b.svg",
        "特殊牌型（二）",
        [
            ("七星高照", seven_stars, "80 分：四风对子 + 中发白对子"),
            ("一色四同顺", four_alike, "80 分：一种花色的四组相同顺子（不得碰杠）"),
            ("十八罗汉", eighteen, "80 分：四组杠子 + 一对将"),
            ("天下归中", winds + [None, ("z", "中"), ("z", "中")], "100 分：四风刻（杠）+ 红中做将"),
            ("四方来财", winds + [None, ("z", "发"), ("z", "发")], "100 分：四风刻（杠）+ 发财做将"),
            ("四大皆空", winds + [None, ("z", "白"), ("z", "白")], "100 分：四风刻（杠）+ 白板做将"),
        ],
    )


# --------------------------------------------------------------- 图 7 时机类加分
def build_bonus_timing():
    card_figure(
        "fig-07-bonus-timing.svg",
        "时机类加分（可累加）与起手胡（固定分值，不叠加）",
        [
            ("门清自摸", "+5", RED, ["门清状态下，胡的那张由自己摸到", "与海底捞月不累计：海底时只算海底"]),
            ("岭上开花", "+10", BLUE, ["开杠后摸到岭上牌自摸", "不需门清，且不累计自摸"]),
            ("海底捞月", "+10", GREEN, ["摸到最后一张牌自摸", "不需门清，且不累计自摸"]),
            ("河底捞鱼", "+10", GOLD, ["最后一张牌胡到别人打出的牌"]),
            ("抢杠", "+5", RED, ["抢别人的加杠牌胡牌", "国士无双可抢暗杠"]),
            ("门清报听", "+5", BLUE, ["只有门清可以报听", "报听后摸到不能胡的牌必须打出"]),
            ("天胡", "+80", GREEN, ["庄家摸完起手牌即胡", "固定 80 分，不叠加任何分数"]),
            ("地胡", "+80", GOLD, ["闲家摸第一张牌即胡，摸牌前无人吃碰杠", "固定 80 分，不叠加任何分数"]),
        ],
    )


# --------------------------------------------------------------- 图 8 开局布局
def build_setup():
    W, H = 720, 640
    tx, ty, tw, th = 200, 176, 340, 280
    cx, cy = tx + tw / 2, ty + th / 2
    seat_gap, wall, r = 74, 11, 23
    p = []

    # 牌桌
    p.append(
        f'<rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="20" fill="{TILE_BG}" '
        f'stroke="{BORDER}" stroke-width="1.6"/>'
    )

    # 牌墙：每家门前 17 摞（四家合计 68 摞 = 136 张），红色 6 摞为留底不摸
    step_w = (tw - 2 * 24 - wall) / 16
    for i in range(17):
        x = tx + 24 + i * step_w
        p.append(
            f'<rect x="{x:.1f}" y="{ty + 12}" width="{wall}" height="{wall}" rx="2.5" '
            f'fill="{TILE_EDGE}" opacity="0.85"/>'
        )
        bottom = RED if i >= 11 else TILE_EDGE
        p.append(
            f'<rect x="{x:.1f}" y="{ty + th - 12 - wall}" width="{wall}" height="{wall}" rx="2.5" '
            f'fill="{bottom}" opacity="0.85"/>'
        )
    step_h = (th - 2 * 30 - wall) / 16
    for i in range(17):
        y = ty + 30 + i * step_h
        for x in (tx + 12, tx + tw - 12 - wall):
            p.append(
                f'<rect x="{x}" y="{y:.1f}" width="{wall}" height="{wall}" rx="2.5" '
                f'fill="{TILE_EDGE}" opacity="0.85"/>'
            )

    # 桌面中央说明
    for i, line in enumerate(
        [
            "牌墙 136 张：每家门前 17 摞，四家共 68 摞",
            "起手：庄家 14 张 · 闲家 13 张",
            "红色 6 摞为留底，始终不摸",
            "逆时针轮转：东 → 南 → 西 → 北",
        ]
    ):
        p.append(text(cx, cy - 48 + i * 32, line, 12.5, MUTED if i else INK, "400" if i else "600", "middle"))

    # 四家座位（与牌桌拉开距离）
    seats = [
        ("东", "庄家 · 先出牌", cx, ty + th + seat_gap, RED),
        ("南", "东的下家", tx + tw + seat_gap, cy, BLUE),
        ("西", "东的对家", cx, ty - seat_gap, GREEN),
        ("北", "东的上家", tx - seat_gap, cy, BLUE),
    ]
    for ch, label, sx, sy, color in seats:
        p.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{r}" fill="{TILE_BG}" stroke="{color}" stroke-width="2"/>')
        p.append(text(sx, sy + 1, ch, 21, color, "700", "middle"))
        dy = r + 14 if sy > cy else -(r + 14)
        p.append(text(sx, sy + dy, label, 12, MUTED, "400", "middle"))

    # 逆时针方向箭头：贴着牌桌四角的小圆弧
    d = 16
    arrows = [
        f"M {tx + tw - 40} {ty + th + d} Q {tx + tw + d} {ty + th + d} {tx + tw + d} {ty + th - 40}",
        f"M {tx + tw + d} {ty + 40} Q {tx + tw + d} {ty - d} {tx + tw - 40} {ty - d}",
        f"M {tx + 40} {ty - d} Q {tx - d} {ty - d} {tx - d} {ty + 40}",
        f"M {tx - d} {ty + th - 40} Q {tx - d} {ty + th + d} {tx + 40} {ty + th + d}",
    ]
    for d_ in arrows:
        p.append(
            f'<path d="{d_}" fill="none" stroke="{MUTED}" stroke-width="1.6" '
            f'stroke-dasharray="5 4" marker-end="url(#arrow)"/>'
        )

    # 底部说明：先每人依次抓 2 摞 × 3 轮，最后一轮庄家抓 1 摞、其余各抓 1 张
    notes = [
        "抓牌：四人按东南西北依次抓 2 摞，共 3 轮，每人 12 张；",
        "最后一轮庄家抓 1 摞、其余三家依次各抓 1 张，随后庄家先出牌。",
    ]
    for i, line in enumerate(notes):
        p.append(text(PAD, H - 50 + i * 22, line, 12.5, MUTED))

    defs = (
        f'<marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>'
    )
    save_svg("fig-08-setup.svg", W, H, "开局布局与抓牌顺序", "".join(p), defs)


# --------------------------------------------------------------- 图 9 结算
def build_scoring():
    card_figure(
        "fig-09-scoring.svg",
        "结算规则：倍数、分摊与取整",
        [
            ("底分", "−10", GOLD, ["算出总分后统一减 10 分", "底分不参与起胡判定"]),
            ("胡牌门槛", "> 16 分", RED, ["按减底分前的原始得分判定", "平胡 19 分可胡，实得 9 分"]),
            ("荒局罚分", "听牌 −5", RED, ["牌墙摸完无人胡牌时", "已经听牌的每家各扣 5 分"]),
            ("庄家胡牌", "×1.5", BLUE, ["庄家胡牌收益 1.5 倍", "庄家放炮同样输 1.5 倍"]),
            ("闲家自摸", "1/2 + 1/4", GREEN, ["庄家支付 1/2", "其余两家各支付 1/4"]),
            ("庄家自摸", "1/3 × 3", GOLD, ["三家平摊，各支付 1/3"]),
            ("放炮", "全额", RED, ["放炮者一人全额支付"]),
            ("取整", "按份", BLUE, ["按分摊份数 4 / 3 / 1 向上取整", "例：19 → 20，庄 10、闲各 5"]),
        ],
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("生成麻将规则配图：")
    build_legend()
    build_base()
    build_bonus_runs()
    build_bonus_sets()
    build_special_a()
    build_special_b()
    build_bonus_timing()
    build_setup()
    build_scoring()
    print("完成。")


if __name__ == "__main__":
    main()
