#!/usr/bin/env python3
"""Fanburst Words (v14) offline radial typography video renderer.

Self-contained in-app renderer using only Python stdlib, Pillow, NumPy,
optional OpenCV (guarded), and ffmpeg (argv pipe, shell=False).
Output: 852x1136 @ 30fps, 106 frames (3.533s) H.264 MP4 + 2x3 QA contact sheet.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

CANVAS_W = 852
CANVAS_H = 1136
FPS = 30
TOTAL_FRAMES = 106
DURATION_SEC = TOTAL_FRAMES / FPS

SKILL_ROOT = Path(__file__).resolve().parent.parent
FONT_LATIN = SKILL_ROOT / "assets" / "fonts" / "MPLUSRounded1c-ExtraBold.ttf"
FONT_CJK = SKILL_ROOT / "assets" / "fonts" / "ZCOOLKuaiLe-Regular.ttf"
SEG_MODEL_PATH = SKILL_ROOT / "assets" / "seg_model.npz"

DEFAULT_WORDS = ["I", "LOVE", "THIS", "SKY", "AT NIGHT"]

# 23 radial fan nodes across 3 concentric tiers spanning [-74 deg, +74 deg] from straight up (0 deg = up)
# Words run RADIALLY ALONG each spoke (matching v14.jpg) with clean angular separation and zero tangential overlap.
# Fields: (slot_idx, spoke_deg, radius_px, font_size, t_start, dur, accent_flag)
FAN_NODE_BLUEPRINT: list[tuple[int, float, float, int, float, float, int]] = [
    # Inner ring (6 nodes) - early crown bloom (clean inner breathing room)
    (0, -66.0, 58.0, 18, 0.04, 0.54, 0),
    (1, -41.0, 64.0, 19, 0.10, 0.56, 1),
    (2, -16.0, 56.0, 18, 0.03, 0.52, 0),
    (0,  16.0, 60.0, 19, 0.08, 0.54, 0),
    (3,  41.0, 66.0, 19, 0.14, 0.56, 1),
    (1,  66.0, 60.0, 18, 0.19, 0.54, 0),
    # Middle ring (8 nodes) - expressive mid fan
    (3, -74.0, 150.0, 27, 0.27, 0.64, 0),
    (1, -52.0, 166.0, 31, 0.33, 0.66, 0),
    (4, -32.0, 160.0, 23, 0.40, 0.66, 1),
    (2, -12.0, 164.0, 30, 0.37, 0.66, 0),
    (0,  11.0, 152.0, 28, 0.45, 0.64, 1),
    (3,  31.0, 170.0, 32, 0.49, 0.68, 0),
    (1,  51.0, 162.0, 29, 0.55, 0.66, 1),
    (3,  72.0, 148.0, 27, 0.61, 0.64, 0),
    # Outer hero ring (9 nodes) - dramatic sunburst crest
    (0, -76.0, 258.0, 38, 0.70, 0.74, 1),
    (4, -58.0, 294.0, 30, 0.78, 0.76, 0),
    (2, -40.0, 298.0, 44, 0.85, 0.78, 0),
    (3, -19.0, 296.0, 48, 0.93, 0.80, 0),
    (0,   2.0, 266.0, 42, 0.99, 0.76, 1),
    (1,  22.0, 294.0, 46, 1.07, 0.78, 0),
    (4,  42.0, 292.0, 30, 1.14, 0.76, 1),
    (1,  60.0, 262.0, 38, 1.21, 0.74, 0),
    (2,  76.0, 232.0, 32, 1.29, 0.72, 1),
]


class RenderError(Exception):
    def __init__(self, code: str, message: str, remedy: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.remedy = remedy
        self.details = details or {}


def emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def parse_hex_color(hex_str: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return default


def resolve_input_path(raw: str, field: str) -> Path:
    if not raw or not isinstance(raw, str):
        raise RenderError(
            "MISSING_INPUT",
            f"Missing required path for '{field}'.",
            f"Provide a valid workspace-relative path for '{field}'.",
            {"field": field},
        )
    if "://" in raw:
        raise RenderError(
            "REMOTE_URL_FORBIDDEN",
            f"Remote URL is not allowed for '{field}'.",
            "Place the local file inside the sandbox workspace and pass its relative path.",
            {"field": field},
        )
    p = Path(raw)
    if not p.is_file():
        raise RenderError(
            "FILE_NOT_FOUND",
            f"File not found for '{field}': {raw}",
            "Verify the file was uploaded into the workspace and pass the exact relative path.",
            {"field": field, "path": raw},
        )
    return p


def cover_crop_box(src_w: int, src_h: int, dst_w: int, dst_h: int, focus: tuple[float, float]) -> tuple[int, int, int, int]:
    src_ar = src_w / max(1, src_h)
    dst_ar = dst_w / max(1, dst_h)
    fx, fy = float(np.clip(focus[0], 0.0, 1.0)), float(np.clip(focus[1], 0.0, 1.0))
    if src_ar > dst_ar:
        crop_h = src_h
        crop_w = int(round(src_h * dst_ar))
        cx = int(round(fx * src_w))
        x0 = max(0, min(src_w - crop_w, cx - crop_w // 2))
        y0 = 0
    else:
        crop_w = src_w
        crop_h = int(round(src_w / dst_ar))
        cy = int(round(fy * src_h))
        y0 = max(0, min(src_h - crop_h, cy - crop_h // 2))
        x0 = 0
    return (x0, y0, x0 + crop_w, y0 + crop_h)


def load_and_validate_mask(mask_path: Path, expected_size: tuple[int, int]) -> Image.Image:
    try:
        raw = ImageOps.exif_transpose(Image.open(mask_path))
    except Exception as exc:
        raise RenderError("INVALID_MASK", f"Cannot open mask image: {exc}", "Provide a valid PNG/JPG mask image.")
    if raw.size != expected_size:
        raise RenderError(
            "MASK_SIZE_MISMATCH",
            f"Mask size {raw.size} does not match photo size {expected_size}.",
            "Regenerate the mask from the original photo so dimensions match.",
        )
    if raw.mode in ("RGBA", "LA"):
        a = np.asarray(raw.getchannel("A"), dtype=np.uint8)
        gray = raw.getchannel("A") if (a.min() < 250 and a.max() > 5) else raw.convert("L")
    else:
        gray = raw.convert("L")
    arr = np.asarray(gray, dtype=np.uint8)
    ratio = float((arr > 127).mean())
    if ratio < 0.003 or ratio > 0.995:
        raise RenderError("DEGENERATE_MASK", "Mask is empty or full-frame.", "Provide a valid foreground cutout mask.")
    return gray


def infer_foreground_seg_model(img_rgb: Image.Image) -> np.ndarray:
    """Bundled pure-NumPy 12->24->1 subject segmentation model."""
    if not SEG_MODEL_PATH.is_file():
        return np.zeros((img_rgb.height, img_rgb.width), dtype=np.float32)

    data = np.load(SEG_MODEL_PATH)
    W1, b1, W2, b2, mu, sd = data["W1"], data["b1"], data["W2"], data["b2"], data["mu"], data["sd"]

    im_s = img_rgb.resize((192, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(im_s, dtype=np.float32) / 255.0
    H, W, _ = arr.shape
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    luma = 0.299 * R + 0.587 * G + 0.114 * B
    cmax = np.max(arr, axis=-1)
    cmin = np.min(arr, axis=-1)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / (cmax + 1e-5), 0.0)

    b_top = np.median(arr[:10, :, :].reshape(-1, 3), axis=0)
    b_left = np.median(arr[:180, :10, :].reshape(-1, 3), axis=0)
    b_right = np.median(arr[:180, -10:, :].reshape(-1, 3), axis=0)
    d_min = np.minimum(
        np.linalg.norm(arr - b_top, axis=-1),
        np.minimum(np.linalg.norm(arr - b_left, axis=-1), np.linalg.norm(arr - b_right, axis=-1)),
    )
    border_color_dist = np.clip(d_min * 1.4, 0.0, 1.0)

    l_top = 0.299 * b_top[0] + 0.587 * b_top[1] + 0.114 * b_top[2]
    l_left = 0.299 * b_left[0] + 0.587 * b_left[1] + 0.114 * b_left[2]
    l_right = 0.299 * b_right[0] + 0.587 * b_right[1] + 0.114 * b_right[2]
    border_luma_diff = np.clip(
        np.minimum(np.abs(luma - l_top), np.minimum(np.abs(luma - l_left), np.abs(luma - l_right))) * 1.8, 0.0, 1.0
    )
    chroma = arr - luma[..., None]
    border_chroma_diff = np.clip(
        np.minimum(
            np.linalg.norm(chroma - (b_top - l_top), axis=-1),
            np.minimum(
                np.linalg.norm(chroma - (b_left - l_left), axis=-1),
                np.linalg.norm(chroma - (b_right - l_right), axis=-1),
            ),
        )
        * 2.8,
        0.0,
        1.0,
    )
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = np.clip((gx + gy) * 5.0, 0.0, 1.0)
    local_grad_energy = np.asarray(
        Image.fromarray((grad * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(4)), dtype=np.float32
    ) / 255.0

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = xx / (W - 1.0), yy / (H - 1.0)
    center_x_prior = np.exp(-((xn - 0.5) / 0.36) ** 2)
    head_p = np.exp(-(((xn - 0.5) / 0.25) ** 2 + ((yn - 0.36) / 0.22) ** 2))
    torso_p = np.exp(-(((xn - 0.5) / 0.42) ** 2 + ((yn - 0.78) / 0.34) ** 2))
    head_torso_prior = np.clip(np.maximum(head_p, torso_p), 0.0, 1.0)

    cb = 0.5 - 0.168736 * R - 0.331264 * G + 0.5 * B
    cr = 0.5 + 0.5 * R - 0.418688 * G - 0.081312 * B
    skin_prob = np.exp(-(((cb - 0.42) / 0.08) ** 2 + ((cr - 0.59) / 0.08) ** 2)) * (luma > 0.15)
    blur_rgb = np.asarray(im_s.filter(ImageFilter.BoxBlur(14)), dtype=np.float32) / 255.0
    cs_contrast = np.clip(np.linalg.norm(arr - blur_rgb, axis=-1) * 2.2, 0.0, 1.0)
    top_sky_penalty = np.clip(1.0 - yn / 0.55, 0.0, 1.0) * np.clip((luma - 0.35) / 0.5, 0.0, 1.0) * (1.0 - local_grad_energy * 0.5)

    passable = (d_min < 0.26).astype(np.float32)
    bg_conn = np.zeros((H, W), dtype=np.float32)
    bg_conn[:6, :] = 1.0
    bg_conn[:190, :6] = 1.0
    bg_conn[:190, -6:] = 1.0
    for _ in range(44):
        nbr = np.maximum.reduce(
            [
                bg_conn,
                np.pad(bg_conn[:-1, :], ((1, 0), (0, 0))),
                np.pad(bg_conn[1:, :], ((0, 1), (0, 0))),
                np.pad(bg_conn[:, :-1], ((0, 0), (1, 0))),
                np.pad(bg_conn[:, 1:], ((0, 0), (0, 1))),
            ]
        )
        bg_conn = np.maximum(bg_conn, nbr * passable)
    bg_conn = np.asarray(
        Image.fromarray((bg_conn * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(3)), dtype=np.float32
    ) / 255.0

    X = np.stack(
        [
            border_color_dist,
            border_luma_diff,
            border_chroma_diff,
            local_grad_energy,
            center_x_prior,
            head_torso_prior,
            yn,
            skin_prob,
            sat,
            cs_contrast,
            top_sky_penalty,
            bg_conn,
        ],
        axis=-1,
    )
    Xn = (X - mu) / (sd + 1e-6)
    prob = 1.0 / (1.0 + np.exp(-np.clip((np.maximum(0.0, Xn @ W1 + b1) @ W2 + b2)[..., 0], -20.0, 20.0)))
    prob = prob * (1.0 - 0.55 * bg_conn * (yn < 0.45))

    pil_b = Image.fromarray(((prob >= 0.52).astype(np.uint8) * 255))
    pil_b = pil_b.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1.5))
    return np.asarray(pil_b.resize((img_rgb.width, img_rgb.height), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def detect_burst_anchor(
    img_rgb: Image.Image,
    fg_prob: np.ndarray,
    explicit_anchor: list[float] | None,
    head_box: list[float] | None,
) -> tuple[float, float, str, bool]:
    """Return (ox, oy, source, protect_lower_subject)."""
    if isinstance(explicit_anchor, (list, tuple)) and len(explicit_anchor) >= 2:
        ax, ay = float(explicit_anchor[0]), float(explicit_anchor[1])
        if max(abs(ax), abs(ay)) <= 1.5:
            ax, ay = ax * CANVAS_W, ay * CANVAS_H
        return float(np.clip(ax, 0.20 * CANVAS_W, 0.80 * CANVAS_W)), float(np.clip(ay, 0.22 * CANVAS_H, 0.60 * CANVAS_H)), "user_anchor", False

    if isinstance(head_box, (list, tuple)) and len(head_box) == 4:
        x0, y0, x1, y1 = [float(v) for v in head_box]
        if max(x0, y0, x1, y1) <= 1.5:
            x0, x1 = x0 * CANVAS_W, x1 * CANVAS_W
            y0, y1 = y0 * CANVAS_H, y1 * CANVAS_H
        cx = float(np.clip(0.5 * (x0 + x1), 0.30 * CANVAS_W, 0.70 * CANVAS_W))
        top_y = y0
        protect_subject = True
        oy = float(np.clip(top_y - 6.0, 0.17 * CANVAS_H, 0.48 * CANVAS_H))
        return cx, oy, "head_box", protect_subject

    # Optional OpenCV face detector to locate head crown (accounting for hair/hat above forehead)
    if cv2 is not None:
        try:
            gray = cv2.equalizeHist(cv2.cvtColor(np.asarray(img_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY))
            haar_dir = getattr(cv2.data, "haarcascades", "")
            for cname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
                cpath = Path(haar_dir) / cname
                if cpath.is_file():
                    det = cv2.CascadeClassifier(str(cpath)).detectMultiScale(gray, 1.08, 4, minSize=(int(CANVAS_W * 0.14), int(CANVAS_W * 0.14)))
                    valid = [b for b in det if 0.14 * CANVAS_H <= (b[1] + 0.5 * b[3]) <= 0.72 * CANVAS_H]
                    if valid:
                        det_sorted = sorted(valid, key=lambda b: int(b[2]) * int(b[3]), reverse=True)
                        fx, fy, fw, fh = [int(v) for v in det_sorted[0]]
                        cx = float(np.clip(fx + fw * 0.5, 0.32 * CANVAS_W, 0.68 * CANVAS_W))
                        # Estimate crown including hair or hat above forehead
                        crown_y = max(0.0, fy - fh * 0.52)
                        # Cross-check with seg_model top above face center
                        fg_col = fg_prob[:, max(0, int(cx - fw * 0.35)) : min(CANVAS_W, int(cx + fw * 0.35))] >= 0.52
                        if fg_col.any():
                            seg_top = float(np.argmax(fg_col.any(axis=1)))
                            if 0.08 * CANVAS_H <= seg_top < fy:
                                crown_y = min(crown_y, seg_top)
                        oy = float(np.clip(crown_y - 4.0, 0.17 * CANVAS_H, 0.48 * CANVAS_H))
                        return cx, oy, "cv2_head_crown", True
        except Exception:
            pass

    # Fallback: bundled seg_model.npz silhouette top
    fg_bin = fg_prob >= 0.50
    ratio = float(fg_bin.mean())
    if 0.04 <= ratio <= 0.85:
        ys, xs = np.where(fg_bin)
        top_thresh = np.percentile(ys, 8)
        top_band = ys <= (top_thresh + 0.08 * CANVAS_H)
        cx = float(np.clip(np.median(xs[top_band]), 0.32 * CANVAS_W, 0.68 * CANVAS_W))
        crown_y = float(top_thresh)
        oy = float(np.clip(crown_y - 6.0, 0.17 * CANVAS_H, 0.48 * CANVAS_H))
        return cx, oy, "seg_model_crown", True

    return CANVAS_W * 0.54, CANVAS_H * 0.36, "default_anchor", False


def contains_cjk(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (0x4E00 <= code <= 0x9FFF) or (0x3000 <= code <= 0x303F) or (0xFF00 <= code <= 0xFFEF):
            return True
    return False


def render_rotated_word_sprite(
    word: str,
    font_size: int,
    angle_deg: float,
    fill_rgb: tuple[int, int, int],
    halo_rgba: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, bool]:
    """3x supersampled premultiplied-alpha rotated typography for razor-sharp diagonals."""
    ss = 3
    font_path = FONT_CJK if contains_cjk(word) else FONT_LATIN
    font = ImageFont.truetype(str(font_path), font_size * ss)
    dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    bbox = dummy.textbbox((0, 0), word, font=font)
    gw = max(1, bbox[2] - bbox[0])
    gh = max(1, bbox[3] - bbox[1])
    ok = gw > 2 and gh > 2
    if not ok:
        font = ImageFont.truetype(str(FONT_CJK), font_size * ss)
        bbox = dummy.textbbox((0, 0), word, font=font)
        gw = max(1, bbox[2] - bbox[0])
        gh = max(1, bbox[3] - bbox[1])
        ok = gw > 2 and gh > 2

    pad = 24
    cw = gw + pad * 2
    ch = gh + pad * 2

    base = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if halo_rgba is not None and halo_rgba[3] > 0:
        sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.text((pad - bbox[0], pad - bbox[1] + 4), word, font=font, fill=halo_rgba)
        sh = sh.filter(ImageFilter.GaussianBlur(5.0))
        base = Image.alpha_composite(base, sh)

    fg = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    fd.text((pad - bbox[0], pad - bbox[1]), word, font=font, fill=(fill_rgb[0], fill_rgb[1], fill_rgb[2], 255))
    comp = Image.alpha_composite(base, fg)

    # Premultiply alpha before rotation to prevent dark/light edge fringing
    arr = np.asarray(comp, dtype=np.float32) / 255.0
    a = arr[..., 3:4]
    pm = np.concatenate([arr[..., :3] * a, a], axis=-1)
    pm_img = Image.fromarray(np.clip(np.rint(pm * 255.0), 0, 255).astype(np.uint8), mode="RGBA")
    # PIL rotate counter-clockwise: negate clockwise angle
    rot_pm = pm_img.rotate(-angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    out_w = max(4, int(round(rot_pm.width / ss)))
    out_h = max(4, int(round(rot_pm.height / ss)))
    down_pm = rot_pm.resize((out_w, out_h), Image.Resampling.LANCZOS)
    down_arr = np.asarray(down_pm, dtype=np.float32) / 255.0
    return down_arr, ok  # premultiplied RGBA float32


def composite_premult_scaled(canvas_f: np.ndarray, pm_sprite: np.ndarray, cx: float, cy: float, scale: float, opacity: float) -> None:
    if opacity <= 0.002 or scale <= 0.05:
        return
    if abs(scale - 1.0) > 0.015:
        sh, sw, _ = pm_sprite.shape
        nw = max(2, int(round(sw * scale)))
        nh = max(2, int(round(sh * scale)))
        pil_s = Image.fromarray(np.clip(np.rint(pm_sprite * 255.0), 0, 255).astype(np.uint8), mode="RGBA")
        sub_pm = np.asarray(pil_s.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    else:
        sub_pm = pm_sprite

    sh, sw, _ = sub_pm.shape
    H, W, _ = canvas_f.shape
    x0 = int(round(cx - sw * 0.5))
    y0 = int(round(cy - sh * 0.5))
    x1, y1 = x0 + sw, y0 + sh
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return

    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    patch = sub_pm[sy0:sy1, sx0:sx1]
    # Premultiplied over: dst = src_pm * op + dst * (1 - src_a * op)
    a = patch[..., 3:4] * opacity
    canvas_f[cy0:cy1, cx0:cx1] = np.clip(patch[..., :3] * opacity + canvas_f[cy0:cy1, cx0:cx1] * (1.0 - a), 0.0, 1.0)


def ease_out_back(u: float, overshoot: float = 1.15) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((u - 1.0) ** 3) + overshoot * ((u - 1.0) ** 2)


def ease_out_cubic(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 1.0 - (1.0 - u) ** 3


def make_qa_contact_sheet(frames: list[tuple[int, float, np.ndarray]], out_path: Path) -> None:
    cols, rows = 3, 2
    tile_w, tile_h = 360, 480
    hdr_h = 32
    gap = 10
    sheet_w = cols * tile_w + (cols + 1) * gap
    sheet_h = rows * (tile_h + hdr_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        label_font = ImageFont.truetype(str(FONT_LATIN), 16)
    except Exception:
        label_font = ImageFont.load_default()

    for idx, (fidx, tsec, arr) in enumerate(frames[:6]):
        r, c = divmod(idx, cols)
        ox = gap + c * (tile_w + gap)
        oy = gap + r * (tile_h + hdr_h + gap)
        draw.rectangle([ox, oy, ox + tile_w, oy + hdr_h], fill=(28, 28, 36))
        draw.text((ox + 10, oy + 7), f"f{fidx:03d}  |  t={tsec:.2f}s", font=label_font, fill=(238, 236, 244))
        thumb = Image.fromarray(arr).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (ox, oy + hdr_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def run_render(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    photos = cfg.get("photos")
    if isinstance(photos, list) and photos:
        photo_raw = photos[0]
    else:
        photo_raw = cfg.get("photo") or cfg.get("source")
    photo_path = resolve_input_path(photo_raw, "photos[0]")

    mask_raw = cfg.get("mask")
    mask_path = resolve_input_path(mask_raw, "mask") if mask_raw else None

    focus_raw = cfg.get("focus", [0.5, 0.45])
    if isinstance(focus_raw, list) and len(focus_raw) == 1 and isinstance(focus_raw[0], list):
        focus_raw = focus_raw[0]
    focus = (float(focus_raw[0]), float(focus_raw[1])) if isinstance(focus_raw, (list, tuple)) and len(focus_raw) >= 2 else (0.5, 0.45)

    text_raw = cfg.get("text", DEFAULT_WORDS)
    if isinstance(text_raw, str):
        words_in = [w.strip() for w in text_raw.split(",") if w.strip()] or [text_raw.strip()]
    elif isinstance(text_raw, list) and text_raw:
        words_in = [str(x).strip() for x in text_raw if str(x).strip()]
    else:
        words_in = list(DEFAULT_WORDS)
    if not words_in:
        words_in = list(DEFAULT_WORDS)
    words_5 = [words_in[i % len(words_in)] for i in range(5)]

    spread = float(np.clip(float(cfg.get("spread", 1.0)), 0.65, 1.30))
    speed = float(np.clip(float(cfg.get("speed", 1.0)), 0.5, 2.0))
    seed = int(cfg.get("seed", 1401))
    explicit_anchor = cfg.get("anchor")
    head_box = cfg.get("head_box")

    # Palette overrides
    pal = cfg.get("palette")
    light_primary = (255, 254, 253)   # #fffefd
    light_accent = (234, 198, 221)    # #eac6dd
    dark_primary = (24, 26, 37)       # #181a25
    dark_accent = (94, 30, 65)        # #5e1e41
    if isinstance(pal, dict):
        if isinstance(pal.get("light"), list) and len(pal["light"]) >= 1:
            light_primary = parse_hex_color(pal["light"][0], light_primary)
            if len(pal["light"]) >= 2:
                light_accent = parse_hex_color(pal["light"][1], light_accent)
        if isinstance(pal.get("dark"), list) and len(pal["dark"]) >= 1:
            dark_primary = parse_hex_color(pal["dark"][0], dark_primary)
            if len(pal["dark"]) >= 2:
                dark_accent = parse_hex_color(pal["dark"][1], dark_accent)

    try:
        orig_img = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    except Exception as exc:
        raise RenderError("INVALID_PHOTO", f"Cannot open photo: {exc}", "Provide a valid JPG/PNG/WebP photo.")

    crop = cover_crop_box(orig_img.width, orig_img.height, CANVAS_W, CANVAS_H, focus)
    B_img = orig_img.crop(crop).resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
    B_u8 = np.asarray(B_img, dtype=np.uint8)
    B_f = B_u8.astype(np.float32) / 255.0
    luma_255 = 0.299 * B_u8[..., 0].astype(np.float32) + 0.587 * B_u8[..., 1].astype(np.float32) + 0.114 * B_u8[..., 2].astype(np.float32)

    strict_mask_P: np.ndarray | None = None
    if mask_path is not None:
        m_gray = load_and_validate_mask(mask_path, orig_img.size)
        m_crop = m_gray.crop(crop).resize((CANVAS_W, CANVAS_H), Image.Resampling.BILINEAR)
        fg_prob = np.asarray(m_crop, dtype=np.float32) / 255.0
        strict_mask_P = fg_prob > 0.5
    else:
        fg_prob = infer_foreground_seg_model(B_img)

    ox, oy, anchor_source, protect_lower = detect_burst_anchor(B_img, fg_prob, explicit_anchor, head_box)

    # Build protective foreground mask ONLY below anchor (or when explicit mask supplied) so face is never covered
    yy = np.arange(CANVAS_H, dtype=np.float32)[:, None]
    if strict_mask_P is not None:
        fg_protect = fg_prob
    elif protect_lower:
        below_ramp = np.clip((yy - (oy - 35.0)) / 50.0, 0.0, 1.0)
        fg_protect = np.clip((fg_prob - 0.38) / 0.42, 0.0, 1.0) * below_ramp
    else:
        below_ramp = np.clip((yy - (oy + 12.0)) / 40.0, 0.0, 1.0)
        fg_protect = np.clip((fg_prob - 0.42) / 0.40, 0.0, 1.0) * below_ramp

    rng = random.Random(seed)
    nodes: list[dict[str, Any]] = []
    all_glyph_ok = True
    margin = 16.0

    # Available headroom above anchor; adapt max radial reach cleanly so outer words fit cleanly in top sky
    max_up_room = max(165.0, oy - 22.0)
    # Keep horizontal wing spread generous while respecting vertical headroom above crown
    vert_scale = min(1.0, max_up_room / 295.0)
    horiz_scale = min(1.0, min(ox - 28.0, CANVAS_W - 28.0 - ox) / 315.0)

    for idx, (slot_i, spoke_deg, base_r, base_fsize, t_start, dur, accent_flag) in enumerate(FAN_NODE_BLUEPRINT):
        word = words_5[slot_i]
        ang_spoke = spoke_deg + rng.uniform(-1.8, 1.8)
        rad_spoke = math.radians(ang_spoke)
        ux, uy = math.sin(rad_spoke), -math.cos(rad_spoke)
        # Elliptical radial reach adapts gracefully when headroom above crown is tighter than side wings
        eff_scale = math.sqrt((ux * horiz_scale) ** 2 + (uy * vert_scale) ** 2) * spread
        target_r = max(44.0, base_r * eff_scale)

        # True radial spoke orientation (matching v14.jpg!):
        # Left rays point up-left -> clockwise tilt +(90 + spoke_deg) = +14..+80 deg
        # Right rays point up-right -> counter-clockwise tilt (spoke_deg - 90) = -80..-14 deg
        if ang_spoke < 0.0:
            text_rot_deg = 90.0 + ang_spoke
        else:
            text_rot_deg = ang_spoke - 90.0

        char_len = max(1, len(word))
        len_factor = 1.0 if char_len <= 5 else max(0.56, 5.4 / char_len)
        size_scale = 0.72 + 0.28 * min(1.0, eff_scale)
        fsize = max(15, int(round(base_fsize * len_factor * size_scale)))

        tx = ox + ux * target_r
        ty = oy + uy * target_r

        # Sample local background luminance around steady-state position (v14 threshold: 142)
        sx0, sx1 = max(0, int(tx - 24)), min(CANVAS_W, int(tx + 24))
        sy0, sy1 = max(0, int(ty - 24)), min(CANVAS_H, int(ty + 24))
        local_luma = float(luma_255[sy0:sy1, sx0:sx1].mean()) if (sx1 > sx0 and sy1 > sy0) else 40.0

        if local_luma > 142.0:
            fill_rgb = dark_accent if accent_flag else dark_primary
            halo = (255, 255, 255, 64) if local_luma < 190.0 else None
        else:
            fill_rgb = light_accent if accent_flag else light_primary
            halo = (10, 8, 16, 86) if local_luma > 68.0 else None

        sprite, g_ok = render_rotated_word_sprite(word, fsize, text_rot_deg, fill_rgb, halo)
        all_glyph_ok = all_glyph_ok and g_ok

        # Auto edge-safety: pull inward or shrink if rotated sprite extends past frame margins
        sh, sw, _ = sprite.shape
        max_r_x = target_r
        if ux < -1e-4:
            max_r_x = min(max_r_x, (ox - sw * 0.5 - margin) / (-ux))
        elif ux > 1e-4:
            max_r_x = min(max_r_x, (CANVAS_W - margin - sw * 0.5 - ox) / ux)
        max_r_y = target_r
        if uy < -1e-4:
            max_r_y = min(max_r_y, (oy - sh * 0.5 - margin) / (-uy))
        safe_r = max(46.0, min(target_r, max_r_x, max_r_y))

        # If safe_r got heavily compressed because of a very long custom word, re-render slightly smaller
        if safe_r < target_r * 0.72 and fsize > 18:
            fsize = max(16, int(round(fsize * 0.78)))
            sprite, g_ok = render_rotated_word_sprite(word, fsize, text_rot_deg, fill_rgb, halo)
            all_glyph_ok = all_glyph_ok and g_ok
            sh, sw, _ = sprite.shape
            max_r_x = target_r
            if ux < -1e-4:
                max_r_x = min(max_r_x, (ox - sw * 0.5 - margin) / (-ux))
            elif ux > 1e-4:
                max_r_x = min(max_r_x, (CANVAS_W - margin - sw * 0.5 - ox) / ux)
            max_r_y = target_r
            if uy < -1e-4:
                max_r_y = min(max_r_y, (oy - sh * 0.5 - margin) / (-uy))
            safe_r = max(46.0, min(target_r, max_r_x, max_r_y))

        nodes.append(
            {
                "word": word,
                "sprite": sprite,
                "ux": ux,
                "uy": uy,
                "r_start": safe_r * 0.16,
                "r_end": safe_r,
                "t_start": t_start / speed,
                "dur": dur / speed,
                "phase": rng.uniform(0.0, 2.0 * math.pi),
                "tier": 0 if idx < 6 else (1 if idx < 14 else 2),
            }
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RenderError("FFMPEG_NOT_FOUND", "ffmpeg is not installed in PATH.", "Ensure ffmpeg is available in the sandbox.")

    outputs_dir = out_dir / "outputs"
    work_dir = out_dir / "work"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = outputs_dir / "final.mp4"
    qa_path = work_dir / "qa_keyframes.png"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{CANVAS_W}x{CANVAS_H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]

    qa_indices = {2, 19, 38, 58, 80, 101}
    qa_frames: list[tuple[int, float, np.ndarray]] = []
    pixel_lock_verified = True

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, shell=False)
    assert proc.stdin is not None
    try:
        for f_idx in range(TOTAL_FRAMES):
            t_sec = f_idx / FPS
            word_canvas = B_f.copy()
            any_drawn = False

            for nd in nodes:
                lt = t_sec - nd["t_start"]
                if lt < 0.0:
                    continue
                any_drawn = True
                u = min(1.0, lt / max(0.05, nd["dur"]))
                r_prog = ease_out_back(u, overshoot=0.95)
                s_prog = ease_out_back(u, overshoot=1.10)
                a_prog = ease_out_cubic(min(1.0, u / 0.42))

                # Subtle ambient float once settled
                float_r = 0.0
                if lt > nd["dur"]:
                    float_r = 2.6 * math.sin((lt - nd["dur"]) * 2.4 + nd["phase"])

                cur_r = nd["r_start"] + (nd["r_end"] - nd["r_start"]) * r_prog + float_r
                cur_x = ox + nd["ux"] * cur_r
                cur_y = oy + nd["uy"] * cur_r
                cur_scale = 0.42 + 0.58 * s_prog
                composite_premult_scaled(word_canvas, nd["sprite"], cur_x, cur_y, cur_scale, a_prog)

            if any_drawn:
                pa = fg_protect[..., None]
                frame_f = word_canvas * (1.0 - pa) + B_f * pa
            else:
                frame_f = B_f

            frame_u8 = np.clip(np.rint(frame_f * 255.0), 0, 255).astype(np.uint8)
            if strict_mask_P is not None:
                frame_u8[strict_mask_P] = B_u8[strict_mask_P]
                if not np.array_equal(frame_u8[strict_mask_P], B_u8[strict_mask_P]):
                    pixel_lock_verified = False

            proc.stdin.write(frame_u8.tobytes())
            if f_idx in qa_indices:
                qa_frames.append((f_idx, t_sec, frame_u8.copy()))

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            raise RenderError(
                "FFMPEG_ENCODE_FAILED",
                f"ffmpeg exited with status {ret}.",
                "Check ffmpeg encoder availability and output directory permissions.",
                {"stderr": stderr_bytes.decode("utf-8", errors="replace")[:500]},
            )
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise

    qa_frames.sort(key=lambda item: item[0])
    make_qa_contact_sheet(qa_frames, qa_path)

    cwd = Path.cwd().resolve()
    try:
        rel_mp4 = mp4_path.resolve().relative_to(cwd).as_posix()
        rel_qa = qa_path.resolve().relative_to(cwd).as_posix()
    except ValueError:
        rel_mp4 = mp4_path.as_posix()
        rel_qa = qa_path.as_posix()

    return {
        "status": "success",
        "artifact": {
            "type": "video/mp4",
            "relative_path": rel_mp4,
            "width": CANVAS_W,
            "height": CANVAS_H,
            "fps": FPS,
            "frames": TOTAL_FRAMES,
            "duration_sec": round(DURATION_SEC, 3),
            "has_audio": False,
        },
        "qa": {
            "keyframes_relative_path": rel_qa,
        },
        "metadata": {
            "anchor": [round(ox / CANVAS_W, 3), round(oy / CANVAS_H, 3)],
            "anchor_source": anchor_source,
            "node_count": len(nodes),
            "word_slots": words_5,
        },
        "checks": {
            "glyph_coverage": "ok" if all_glyph_ok else "partial",
            "external_network_urls": 0,
            "original_pixel_lock": "verified" if (strict_mask_P is not None and pixel_lock_verified) else "auto_protected",
        },
        "visual_review": "not_performed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fanburst Words (v14) offline renderer.")
    parser.add_argument("--out", required=True, help="Output directory inside workspace.")
    parser.add_argument("--config-json", dest="config_json", default=None, help="JSON config string.")
    parser.add_argument("--config", dest="config_path", default=None, help="Optional JSON config file or '-' for stdin.")
    args = parser.parse_args()

    try:
        if args.config_json is not None:
            cfg = json.loads(args.config_json)
        elif args.config_path == "-":
            cfg = json.loads(sys.stdin.read())
        elif args.config_path is not None:
            cfg = json.loads(Path(args.config_path).read_text(encoding="utf-8"))
        else:
            raise RenderError("MISSING_CONFIG", "No --config-json provided.", "Pass task parameters via --config-json '<json>'.")
        if not isinstance(cfg, dict):
            raise RenderError("INVALID_CONFIG", "Config root must be a JSON object.", "Pass a JSON object to --config-json.")

        result = run_render(cfg, Path(args.out))
        emit_json(result)
        return 0
    except RenderError as err:
        emit_json(
            {
                "status": "failed",
                "error": {
                    "code": err.code,
                    "message": err.message,
                    "remedy": err.remedy,
                    "details": err.details,
                },
            }
        )
        return 1
    except json.JSONDecodeError as exc:
        emit_json(
            {
                "status": "failed",
                "error": {
                    "code": "INVALID_JSON",
                    "message": f"Invalid JSON in --config-json: {exc}",
                    "remedy": "Ensure valid double-quoted JSON wrapped in single quotes.",
                    "details": {},
                },
            }
        )
        return 1
    except Exception as exc:
        emit_json(
            {
                "status": "failed",
                "error": {
                    "code": "UNEXPECTED_ERROR",
                    "message": str(exc),
                    "remedy": "Verify input paths and config values and retry once.",
                    "details": {"type": type(exc).__name__},
                },
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
