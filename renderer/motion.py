"""
Engine dựng video motion graphics kiểu "Tình Báo Thị Trường" / Finpath.

Kịch bản (videos.script) có "style": "motion" và danh sách "beats".
Mỗi beat = 1 câu thoại + 1 bố cục: chữ đánh máy, ô sơ đồ, mũi tên, ảnh thẻ,
số đếm, biểu đồ cột, hình người, cờ, dấu mộc. Thời điểm xuất hiện của từng
phần tử gắn với từ khoá trong câu thoại (đồng bộ theo giọng đọc).

Chạy thử local (giọng giả, ảnh giả):
  python motion.py samples/thue_my_motion.json --stills 1.0,5.5,12
  python motion.py samples/thue_my_motion.json --render out.mp4
"""
import asyncio
import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1080, 1920, 30
SR = 44100
HERE = Path(__file__).resolve().parent
FONT_DIR = Path(os.getenv("MOTION_FONT_DIR") or HERE / "assets" / "fonts")

C = {
    "bg": (22, 22, 22), "grid": (40, 40, 40), "lime": (196, 255, 58), "red": (255, 64, 64),
    "white": (255, 255, 255), "blue": (58, 108, 255), "gray": (150, 150, 150),
    "dark": (30, 30, 30), "yellow": (255, 214, 0), "black": (0, 0, 0),
}
TRANS_F = 7          # số khung hình mỗi nửa chuyển cảnh
LEAD = 0.25          # giây chờ trước khi bắt đầu đọc trong mỗi beat
TAIL = 0.55          # giây sau khi đọc xong


def col(name):
    if isinstance(name, (list, tuple)):
        return tuple(name)
    if isinstance(name, str) and name.startswith("#"):
        h = name.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return C.get(name or "white", C["white"])


# ------------------------------------------------------------------ font
FONT_FILES = {"black": "Mont-BlackItalic.ttf", "xbi": "Mont-XBoldItalic.ttf",
              "semi_i": "Mont-SemiItalic.ttf", "xb": "Mont-XBold.ttf", "semi": "Mont-Semi.ttf"}
_GF = "https://github.com/google/fonts/raw/main/ofl/montserrat/"


def ensure_fonts():
    if all((FONT_DIR / f).exists() for f in FONT_FILES.values()):
        return
    import requests
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    src = {}
    for name in ("Montserrat-Italic%5Bwght%5D.ttf", "Montserrat%5Bwght%5D.ttf"):
        p = FONT_DIR / name.replace("%5B", "[").replace("%5D", "]")
        if not p.exists():
            p.write_bytes(requests.get(_GF + name, timeout=120).content)
        src["i" if "Italic" in name else "r"] = p
    for key, w, f in [("i", 900, "black"), ("i", 800, "xbi"), ("i", 600, "semi_i"),
                      ("r", 800, "xb"), ("r", 600, "semi")]:
        instantiateVariableFont(TTFont(src[key]), {"wght": w}).save(FONT_DIR / FONT_FILES[f])


_fonts = {}


def font(kind, size):
    key = (kind, int(size))
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(str(FONT_DIR / FONT_FILES.get(kind, FONT_FILES["xbi"])), int(size))
    return _fonts[key]


# ------------------------------------------------------------------ easing
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def e_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def e_io(x):
    x = clamp(x)
    return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2


def e_back(x, s=1.9):
    x = clamp(x)
    return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


def lerp(a, b, t):
    return a + (b - a) * t


# ------------------------------------------------------------------ sprite
class Sprite:
    """Ảnh RGBA (numpy) + thông tin hiện chữ kiểu đánh máy."""

    def __init__(self, rgba, lines=None):
        self.a = rgba
        self.lines = lines or []     # [(y0, y1, [x_right_of_char...]), ...]
        self.n = sum(len(l[2]) for l in self.lines)
        self._scaled = {}

    def scaled(self, s):
        k = round(s, 3)
        if k not in self._scaled:
            h, w = self.a.shape[:2]
            nw, nh = max(1, int(w * k)), max(1, int(h * k))
            self._scaled[k] = cv2.resize(self.a, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        return self._scaled[k]

    def revealed(self, p):
        """Bản sao chỉ hiện p (0..1) số ký tự đầu."""
        if p >= 1 or not self.lines:
            return self.a
        out = self.a.copy()
        left = int(round(p * self.n))
        for y0, y1, xs in self.lines:
            k = min(left, len(xs))
            left -= k
            x = xs[k - 1] if k > 0 else 0
            out[y0:y1, int(x):, 3] = 0
        return out


def pil_to_np(img):
    return np.ascontiguousarray(np.array(img.convert("RGBA")))


def blit(frame, rgba, cx, cy, scale=1.0, alpha=1.0, anchor=(0.5, 0.5), spr=None):
    if alpha <= 0.004 or scale <= 0.01:
        return
    if spr is not None and abs(scale - 1) > 0.003:
        rgba = spr.scaled(scale) if rgba is spr.a else cv2.resize(
            rgba, (max(1, int(rgba.shape[1] * scale)), max(1, int(rgba.shape[0] * scale))),
            interpolation=cv2.INTER_LINEAR)
    elif abs(scale - 1) > 0.003:
        rgba = cv2.resize(rgba, (max(1, int(rgba.shape[1] * scale)), max(1, int(rgba.shape[0] * scale))),
                          interpolation=cv2.INTER_LINEAR)
    h, w = rgba.shape[:2]
    x0, y0 = int(round(cx - w * anchor[0])), int(round(cy - h * anchor[1]))
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if fx0 >= fx1 or fy0 >= fy1:
        return
    s = rgba[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    a = s[..., 3:4].astype(np.float32) * (alpha / 255.0)
    roi = frame[fy0:fy1, fx0:fx1]
    roi[:] = (roi * (1 - a) + s[..., :3] * a).astype(np.uint8)


# ------------------------------------------------------------------ chữ
TAG = re.compile(r"\[(g|r|w|y|b|gray)\](.*?)(?:\[/\1\]|(?=\n)|$)", re.S)
TAGCOL = {"g": "lime", "r": "red", "w": "white", "y": "yellow", "b": "blue", "gray": "gray"}


def parse_markup(text, default="white"):
    """'Thuế [g]0%[/g]' -> [(chunk, color), ...]"""
    out, pos = [], 0
    for m in TAG.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], default))
        out.append((m.group(2), TAGCOL[m.group(1)]))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], default))
    return out


def wrap_runs(runs, fnt, max_w, draw):
    """Chia dòng giữ màu từng chữ. Trả về [[(word, color), ...], ...]"""
    lines = []
    for raw_line in _split_lines(runs):
        words = []
        for chunk, c in raw_line:
            for i, w in enumerate(re.split(r"(\s+)", chunk)):
                if w and not w.isspace():
                    words.append((w, c))
        cur, cur_w = [], 0
        for w, c in words:
            ww = draw.textlength(w + " ", font=fnt)
            if cur and cur_w + draw.textlength(w, font=fnt) > max_w:
                lines.append(cur)
                cur, cur_w = [], 0
            cur.append((w, c))
            cur_w += ww
        lines.append(cur)
    return lines


def _split_lines(runs):
    lines, cur = [], []
    for chunk, c in runs:
        parts = chunk.split("\n")
        for i, p in enumerate(parts):
            if i > 0:
                lines.append(cur)
                cur = []
            if p:
                cur.append((p, c))
    lines.append(cur)
    return lines


def text_sprite(text, size=80, kind="black", color="white", max_w=920, align="center",
                lh=1.08, shadow=True, upper=False, ss=2):
    if upper:
        text = re.sub(r"(\[/?\w+\])|([^\[]+)", lambda m: m.group(1) or m.group(2).upper(), text)
    fnt = font(kind, size * ss)
    tmp = ImageDraw.Draw(Image.new("L", (8, 8)))
    lines = wrap_runs(parse_markup(text, color), fnt, max_w * ss, tmp)
    asc, desc = fnt.getmetrics()
    line_h = int(size * ss * lh)
    widths = [sum(tmp.textlength(w + " ", font=fnt) for w, _ in ln) - tmp.textlength(" ", font=fnt) if ln else 0
              for ln in lines]
    pad = int(size * ss * 0.35)
    bw = int(max(widths + [1]) + pad * 2)
    bh = int(line_h * (len(lines) - 1) + asc + desc + pad * 2)
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    info = []
    space = tmp.textlength(" ", font=fnt)
    for li, ln in enumerate(lines):
        x = pad if align == "left" else (bw - widths[li]) / 2 if align == "center" else bw - pad - widths[li]
        y = pad + li * line_h
        xs = []
        for w, c in ln:
            for ch_i in range(len(w)):
                xs.append(x + tmp.textlength(w[:ch_i + 1], font=fnt) + size * ss * 0.12)
            d.text((x, y), w, font=fnt, fill=col(c) + (255,))
            x += tmp.textlength(w, font=fnt) + space
        info.append([y - pad * 0.3, y + asc + desc + pad * 0.6, xs])
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        alpha = img.split()[3].filter(ImageFilter.GaussianBlur(size * ss * 0.09))
        sh.putalpha(alpha.point(lambda v: int(v * 0.75)))
        base = Image.new("RGBA", img.size, (0, 0, 0, 0))
        base.alpha_composite(sh, (0, int(size * ss * 0.05)))
        base.alpha_composite(img)
        img = base
    img = img.resize((bw // ss, bh // ss), Image.LANCZOS)
    lines_info = [(int(y0 / ss), int(math.ceil(y1 / ss)), [x / ss for x in xs]) for y0, y1, xs in info]
    return Sprite(pil_to_np(img), lines_info)


# ------------------------------------------------------------------ hình vẽ sẵn
def rounded(w, h, r, fill=None, outline=None, width=0, ss=2):
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((width * ss / 2, width * ss / 2, w * ss - 1 - width * ss / 2, h * ss - 1 - width * ss / 2),
                        r * ss, fill=fill, outline=outline, width=width * ss)
    return img.resize((w, h), Image.LANCZOS)


def box_sprite(label, caption="", color="lime", w=None, size=64, fill=(28, 28, 28, 235), label_color=None):
    lab = text_sprite(label, size=size, kind="black", color=label_color or color, shadow=False, max_w=w - 60 if w else 820)
    cap = text_sprite(caption, size=int(size * 0.42), kind="semi_i", color="white", shadow=False,
                      max_w=w - 50 if w else 820) if caption else None
    lw = lab.a.shape[1] + 20
    cw = cap.a.shape[1] if cap else 0
    bw = w or int(max(lw, cw) + 50)
    bh = int(lab.a.shape[0] + (cap.a.shape[0] - size * 0.25 if cap else 0) + 30)
    img = Image.new("RGBA", (bw + 24, bh + 24), (0, 0, 0, 0))
    sh = rounded(bw, bh, 18, fill=(0, 0, 0, 160)).filter(ImageFilter.GaussianBlur(9))
    img.alpha_composite(sh, (12, 18))
    img.alpha_composite(rounded(bw, bh, 18, fill=fill, outline=col(color) + (255,), width=5), (12, 12))
    y = 12 + 12
    if cap:
        img.alpha_composite(Image.fromarray(cap.a), (12 + (bw - cap.a.shape[1]) // 2, y))
        y += int(cap.a.shape[0] - size * 0.28)
    img.alpha_composite(Image.fromarray(lab.a), (12 + (bw - lab.a.shape[1]) // 2, y))
    return Sprite(pil_to_np(img))


def person_sprite(size, color="white"):
    ss = 3
    s = size * ss
    img = Image.new("RGBA", (s, int(s * 1.25)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = col(color) + (255,)
    d.ellipse((s * .3, 0, s * .7, s * .4), fill=c)
    d.rounded_rectangle((s * .12, s * .46, s * .88, s * 1.2), radius=s * .3, fill=c)
    d.rectangle((s * .12, s * 1.0, s * .88, s * 1.25), fill=(0, 0, 0, 0))
    return Sprite(pil_to_np(img.resize((size, int(size * 1.25)), Image.LANCZOS)))


def star_pts(cx, cy, r):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.382
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def flag_sprite(kind, w=220):
    h = int(w * 2 / 3)
    ss = 3
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if kind == "vn":
        d.rectangle((0, 0, w * ss, h * ss), fill=(218, 37, 29, 255))
        d.polygon(star_pts(w * ss / 2, h * ss / 2, h * ss * 0.3), fill=(255, 255, 0, 255))
    else:
        sh = h * ss / 13
        for i in range(13):
            d.rectangle((0, i * sh, w * ss, (i + 1) * sh), fill=(178, 34, 52, 255) if i % 2 == 0 else (255, 255, 255, 255))
        cw, ch = w * ss * 0.42, sh * 7
        d.rectangle((0, 0, cw, ch), fill=(60, 59, 110, 255))
        for r in range(5):
            for c in range(6):
                x, y = cw * (c + .5) / 6, ch * (r + .5) / 5
                d.ellipse((x - sh * .25, y - sh * .25, x + sh * .25, y + sh * .25), fill=(255, 255, 255, 255))
    img = img.resize((w, h), Image.LANCZOS)
    mask = rounded(w, h, 10, fill=(255, 255, 255, 255)).split()[3]
    img.putalpha(mask)
    out = Image.new("RGBA", (w + 30, h + 30), (0, 0, 0, 0))
    out.alpha_composite(rounded(w, h, 10, fill=(0, 0, 0, 170)).filter(ImageFilter.GaussianBlur(8)), (15, 20))
    out.alpha_composite(rounded(w + 8, h + 8, 13, fill=(255, 255, 255, 255)), (11, 11))
    out.alpha_composite(img, (15, 15))
    return Sprite(pil_to_np(out))


def photo_sprite(path, w, h, caption="", cap_color="lime", border=10):
    img = Image.open(path).convert("RGB")
    s = max(w / img.width, h / img.height)
    img = img.resize((math.ceil(img.width * s), math.ceil(img.height * s)), Image.LANCZOS)
    l, t = (img.width - w) // 2, (img.height - h) // 2
    img = img.crop((l, t, l + w, t + h))
    cap = text_sprite(caption, size=40, kind="xbi", color=cap_color, max_w=w + 100) if caption else None
    ch = cap.a.shape[0] - 10 if cap else 0
    out = Image.new("RGBA", (w + border * 2 + 40, h + border * 2 + 40 + ch), (0, 0, 0, 0))
    out.alpha_composite(rounded(w + border * 2, h + border * 2, 8, fill=(0, 0, 0, 190)).filter(ImageFilter.GaussianBlur(12)), (20, 28))
    out.alpha_composite(rounded(w + border * 2, h + border * 2, 8, fill=(255, 255, 255, 255)), (20, 20))
    out.paste(img, (20 + border, 20 + border))
    if cap:
        out.alpha_composite(Image.fromarray(cap.a), ((out.width - cap.a.shape[1]) // 2, h + border * 2 + 22))
    return Sprite(pil_to_np(out))


def stamp_sprite(text, color="red", size=86):
    t = text_sprite(text, size=size, kind="black", color=color, shadow=False)
    tw, th = t.a.shape[1], t.a.shape[0]
    img = Image.new("RGBA", (tw + 40, th + 10), (0, 0, 0, 0))
    img.alpha_composite(rounded(tw + 10, th - 20, 14, outline=col(color) + (255,), width=8), (15, 15))
    img.alpha_composite(Image.fromarray(t.a), (20, 5))
    a = np.array(img)
    rng = np.random.default_rng(7)  # vết mộc loang
    noise = rng.random(a.shape[:2]) > 0.12
    a[..., 3] = (a[..., 3] * noise).astype(np.uint8)
    return Sprite(a)


def placeholder_image(path, label, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((1536, 1024, 3), np.uint8)
    c1, c2 = rng.integers(20, 90, 3), rng.integers(60, 160, 3)
    for y in range(1536):
        a[y] = (c1 + (c2 - c1) * (y / 1536)).astype(np.uint8)
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    d.text((60, 700), label[:30], font=font("xbi", 60), fill=(255, 255, 255))
    img.save(path)


# ------------------------------------------------------------------ nền
_vig = None


def vignette():
    global _vig
    if _vig is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
        v = np.clip(1.05 - 0.55 * r ** 2, 0.25, 1.0)
        _vig = np.dstack([v] * 3)
        _vig = (_vig * 255).astype(np.uint8)
    return _vig


class Background:
    def __init__(self, spec, images):
        self.kind = spec.get("type", "grid")
        self.dim = float(spec.get("dim", 0.42))
        self.img = None
        if self.kind == "image":
            p = images.get(spec.get("img"))
            if p and Path(p).exists():
                im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                bw, bh = int(W * 1.25), int(H * 1.25)
                s = max(bw / im.shape[1], bh / im.shape[0])
                im = cv2.resize(im, (math.ceil(im.shape[1] * s), math.ceil(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
                y0, x0 = (im.shape[0] - bh) // 2, (im.shape[1] - bw) // 2
                im = im[y0:y0 + bh, x0:x0 + bw]
                gray = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
                im = cv2.addWeighted(im, 0.55, gray, 0.45, 0)       # giảm bão hoà như ảnh vệ tinh
                self.img = cv2.convertScaleAbs(im, alpha=self.dim)
            else:
                self.kind = "grid"

    def render(self, t, dur, cam):
        cx, cy, z = cam
        if self.kind == "image":
            s = (1.0 + 0.07 * t / max(dur, 1)) * (0.92 + 0.08 * z)
            ih, iw = self.img.shape[:2]
            ox = (cx - W / 2) * 0.25
            oy = (cy - H / 2) * 0.25
            M = np.float32([[s, 0, W / 2 - s * (iw / 2 + ox)], [0, s, H / 2 - s * (ih / 2 + oy)]])
            f = cv2.warpAffine(self.img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:
            f = np.empty((H, W, 3), np.uint8)
            f[:] = C["bg"]
            sp = 96 * z
            ox = (W / 2 - cx * z) % sp
            oy = (H / 2 - cy * z) % sp
            x = ox
            while x < W:
                cv2.line(f, (int(x), 0), (int(x), H), C["grid"], 2)
                x += sp
            y = oy
            while y < H:
                cv2.line(f, (0, int(y)), (W, int(y)), C["grid"], 2)
                y += sp
        return cv2.multiply(f, vignette(), scale=1 / 255)


# ------------------------------------------------------------------ phần tử
class El:
    def __init__(self, spec, beat):
        self.s = spec
        self.t0 = beat.when(spec.get("at", 0)) + float(spec.get("dt", 0))
        out = spec.get("out")
        self.t1 = beat.dur - 0.05 if out in ("end", True) else (beat.when(out) if out is not None else None)
        self.x, self.y = float(spec.get("x", W / 2)), float(spec.get("y", H / 2))
        self.scale = float(spec.get("scale", 1))

    def life(self, t):
        """(tiến độ vào 0..1, tiến độ ra 0..1) hoặc None nếu chưa xuất hiện / đã tắt"""
        if t < self.t0:
            return None
        pin = (t - self.t0)
        pout = 0.0
        if self.t1 is not None:
            if t >= self.t1:
                return None
            pout = clamp(1 - (self.t1 - t) / float(self.s.get("out_dur", 0.35)))
        return pin, pout

    def sfx(self):
        return [(self.t0, self.s.get("sfx", "pop"))]

    def screen(self, cam, x=None, y=None):
        cx, cy, z = cam
        x = self.x if x is None else x
        y = self.y if y is None else y
        return (x - cx) * z + W / 2, (y - cy) * z + H / 2, z


class Title(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.spr = text_sprite(spec["text"], size=spec.get("size", 92), kind=spec.get("font", "black"),
                               color=spec.get("color", "white"), max_w=spec.get("max_w", 940),
                               align=spec.get("align", "center"), upper=spec.get("upper", False))
        self.anim = spec.get("anim", "type")
        self.cps = float(spec.get("cps", 38))  # ký tự / giây khi đánh máy

    def sfx(self):
        return [(self.t0, self.s.get("sfx", "type" if self.anim == "type" else "pop"))]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        anchor = (0.5, 0.5) if self.s.get("align", "center") == "center" else (0, 0.5)
        if self.anim == "type":
            p = clamp(pin * self.cps / max(self.spr.n, 1))
            if pout > 0:
                p = min(p, 1 - pout)
            blit(f, self.spr.revealed(p), sx, sy, z * self.scale, 1.0, anchor)
        elif self.anim == "rise":
            k = e_out(pin / 0.45)
            blit(f, self.spr.a, sx, sy + 60 * (1 - k), z * self.scale, k * (1 - pout), anchor, spr=self.spr)
        else:  # pop
            k = e_back(pin / 0.38)
            blit(f, self.spr.a, sx, sy, z * self.scale * (0.6 + 0.4 * k) * (1 - 0.3 * pout), clamp(pin / 0.15) * (1 - pout),
                 anchor, spr=self.spr)


class Box(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.spr = box_sprite(spec.get("label", ""), spec.get("caption", ""), spec.get("color", "lime"),
                              spec.get("w"), spec.get("size", 60), label_color=spec.get("label_color"))
        self.flags = [flag_sprite(k, int(spec.get("flag_w", 110))) for k in spec.get("flags", [])]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_back(pin / 0.4)
        sc = z * self.scale * (0.5 + 0.5 * k) * (1 - 0.4 * pout)
        al = clamp(pin / 0.12) * (1 - pout)
        blit(f, self.spr.a, sx, sy, sc, al, spr=self.spr)
        if self.flags:
            bh = self.spr.a.shape[0] * sc
            n = len(self.flags)
            for i, fl in enumerate(self.flags):
                k2 = e_back((pin - 0.15 - i * 0.1) / 0.4)
                fx = sx + (i - (n - 1) / 2) * fl.a.shape[1] * 0.95 * sc
                blit(f, fl.a, fx, sy - bh / 2 - fl.a.shape[0] * 0.35 * sc, sc * k2, al * clamp(k2 * 3), spr=fl)


class Flag(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.spr = flag_sprite(spec.get("kind", "vn"), int(spec.get("w", 220)))

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_back(pin / 0.4)
        blit(f, self.spr.a, sx, sy, z * self.scale * k * (1 - 0.4 * pout), clamp(pin / 0.1) * (1 - pout), spr=self.spr)


class Photo(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        path = beat.images.get(spec.get("img"))
        if not path or not Path(path).exists():
            path = beat.work / f"ph_{spec.get('img')}.png"
            placeholder_image(path, spec.get("img", "?"), hash(spec.get("img")) % 99)
        self.spr = photo_sprite(path, int(spec.get("w", 600)), int(spec.get("h", 420)),
                                spec.get("caption", ""), spec.get("cap_color", "lime"))
        rot = float(spec.get("rot", 0))
        if rot:
            im = Image.fromarray(self.spr.a).rotate(rot, resample=Image.BICUBIC, expand=True)
            self.spr = Sprite(pil_to_np(im))

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_back(pin / 0.45, 1.5)
        drift = 1 + 0.03 * clamp(pin / 6)
        blit(f, self.spr.a, sx, sy, z * self.scale * (0.55 + 0.45 * k) * drift * (1 - 0.4 * pout),
             clamp(pin / 0.12) * (1 - pout), spr=self.spr)


def fmt_num(v, dec, sep=","):
    s = f"{v:,.{dec}f}"
    return s.replace(",", "§").replace(".", sep).replace("§", ".")


class Number(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.cache = {}
        lab = spec.get("label")
        self.lab = text_sprite(lab, size=spec.get("label_size", 46), kind="xbi", max_w=900) if lab else None

    def sfx(self):
        return [(self.t0, "count")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        s = self.s
        v = float(s["value"]) * e_out(pin / float(s.get("count", 0.9)))
        txt = f"{s.get('prefix', '')}{fmt_num(v, int(s.get('dec', 0)))}{s.get('suffix', '')}"
        if txt not in self.cache:
            self.cache[txt] = text_sprite(txt, size=s.get("size", 220), kind="black", color=s.get("color", "lime"))
        spr = self.cache[txt]
        sx, sy, z = self.screen(cam)
        k = e_back(pin / 0.35)
        al = clamp(pin / 0.1) * (1 - pout)
        sc = z * self.scale * (0.7 + 0.3 * k)
        blit(f, spr.a, sx, sy, sc, al)
        if self.lab:
            k2 = e_out((pin - 0.25) / 0.4)
            blit(f, self.lab.a, sx, sy + spr.a.shape[0] * 0.42 * sc + self.lab.a.shape[0] * 0.5 * z + 20 * (1 - k2),
                 z * self.scale, al * k2, spr=self.lab)


class Arrow(El):
    def sfx(self):
        return [(self.t0, "swish")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        pts = [self.screen(cam, x, y)[:2] for x, y in self.s["pts"]]
        z = cam[2]
        c = col(self.s.get("color", "white"))
        th = max(2, int(5 * z))
        p = e_io(pin / float(self.s.get("dur", 0.45)))
        segs = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        total, left = sum(segs), sum(segs) * p
        al = 1 - pout
        if al < 0.99:
            ov = f.copy()
        else:
            ov = f
        end = pts[0]
        for i, L in enumerate(segs):
            if left <= 0:
                break
            a, b = pts[i], pts[i + 1]
            r = min(1, left / L)
            end = (a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r)
            if self.s.get("dash"):
                n = int(L * r / 22)
                for j in range(n):
                    if j % 2 == 0:
                        q0 = (a[0] + (b[0] - a[0]) * j * 22 / L, a[1] + (b[1] - a[1]) * j * 22 / L)
                        q1 = (a[0] + (b[0] - a[0]) * min((j + 1) * 22, L * r) / L, a[1] + (b[1] - a[1]) * min((j + 1) * 22, L * r) / L)
                        cv2.line(ov, tuple(map(int, q0)), tuple(map(int, q1)), c, th, cv2.LINE_AA)
            else:
                cv2.line(ov, tuple(map(int, a)), tuple(map(int, end)), c, th, cv2.LINE_AA)
            left -= L
            last_dir = (b[0] - a[0], b[1] - a[1])
        if p > 0.02 and self.s.get("head", True):
            dx, dy = last_dir
            n = math.hypot(dx, dy) or 1
            dx, dy = dx / n, dy / n
            hl = 26 * z
            tip = end
            p1 = (tip[0] - dx * hl - dy * hl * 0.6, tip[1] - dy * hl + dx * hl * 0.6)
            p2 = (tip[0] - dx * hl + dy * hl * 0.6, tip[1] - dy * hl - dx * hl * 0.6)
            cv2.fillConvexPoly(ov, np.int32([tip, p1, p2]), c, cv2.LINE_AA)
        if ov is not f:
            cv2.addWeighted(ov, al, f, 1 - al, 0, f)


class Bars(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.items = spec["items"]
        self.labels = [text_sprite(it["label"], size=spec.get("label_size", 40), kind="xbi", max_w=300) for it in self.items]
        self.times = [beat.when(it.get("at", spec.get("at", 0))) for it in self.items]
        self.cache = {}

    def sfx(self):
        return [(tt, "count") for tt in self.times]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        _, pout = lf
        s = self.s
        n = len(self.items)
        bw, bh = float(s.get("w", 900)), float(s.get("h", 900))
        vmax = float(s.get("max", max(it["value"] for it in self.items)))
        gap = bw / n
        z = cam[2]
        al = 1 - pout
        base_y = self.y + bh / 2
        bx0, by0, _ = self.screen(cam, self.x - bw / 2 - 20, base_y)
        bx1, _, _ = self.screen(cam, self.x + bw / 2 + 20, base_y)
        cv2.line(f, (int(bx0), int(by0)), (int(bx1), int(by0)), (120, 120, 120), max(2, int(3 * z)), cv2.LINE_AA)
        for i, it in enumerate(self.items):
            pin = t - self.times[i]
            if pin < 0:
                continue
            g = e_out(pin / 0.8)
            v = it["value"] * g
            hh = bh * 0.78 * (v / vmax)
            cx = self.x - bw / 2 + gap * (i + .5)
            x0, y0, _ = self.screen(cam, cx - gap * 0.32, base_y - hh)
            x1, y1, _ = self.screen(cam, cx + gap * 0.32, base_y)
            c = col(it.get("color", "lime"))
            ov = f.copy() if al < 0.99 else f
            cv2.rectangle(ov, (int(x0), int(y0)), (int(x1), int(y1)), c, -1, cv2.LINE_AA)
            if ov is not f:
                cv2.addWeighted(ov, al, f, 1 - al, 0, f)
            txt = fmt_num(v, int(s.get("dec", 1))).rstrip("0").rstrip(",") + s.get("unit", "%")
            if txt not in self.cache:
                self.cache[txt] = text_sprite(txt, size=s.get("value_size", 70), kind="black", color=it.get("color", "lime"))
            vs = self.cache[txt]
            sx, sy, _ = self.screen(cam, cx, base_y - hh)
            blit(f, vs.a, sx, sy - vs.a.shape[0] * 0.42 * z, z, al * clamp(pin / 0.15))
            lx, ly, _ = self.screen(cam, cx, base_y)
            lab = self.labels[i]
            blit(f, lab.a, lx, ly + lab.a.shape[0] * 0.5 * z + 6, z, al * clamp(pin / 0.2), spr=lab)


class People(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        sz = int(spec.get("size", 70))
        self.white = person_sprite(sz, spec.get("color", "white"))
        self.red = person_sprite(sz, spec.get("alt_color", "red"))
        self.alt_t = beat.when(spec["alt_at"]) if "alt_at" in spec else None

    def sfx(self):
        out = [(self.t0, "pop")]
        if self.alt_t is not None:
            out.append((self.alt_t, "alert"))
        return out

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        s = self.s
        n, cols = int(s.get("n", 10)), int(s.get("cols", 5))
        sp = float(s.get("spacing", 110))
        rows = math.ceil(n / cols)
        alt_n = int(s.get("alt_n", 0))
        for i in range(n):
            r, c = divmod(i, cols)
            x = self.x + (c - (cols - 1) / 2) * sp
            y = self.y + (r - (rows - 1) / 2) * sp * 1.3
            sx, sy, z = self.screen(cam, x, y)
            k = e_back((pin - i * 0.04) / 0.35)
            spr = self.white
            if self.alt_t is not None and t >= self.alt_t + (n - 1 - i) * 0.05 and i >= n - alt_n:
                spr = self.red
            blit(f, spr.a, sx, sy, z * k, clamp(k * 2) * (1 - pout), spr=spr)


class Stamp(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        sp = stamp_sprite(spec["text"], spec.get("color", "red"), spec.get("size", 86))
        im = Image.fromarray(sp.a).rotate(float(spec.get("rot", 8)), resample=Image.BICUBIC, expand=True)
        self.spr = Sprite(pil_to_np(im))

    def sfx(self):
        return [(self.t0, "stamp")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_out(pin / 0.18)
        blit(f, self.spr.a, sx, sy, z * self.scale * (1.8 - 0.8 * k), clamp(pin / 0.1) * (1 - pout), spr=self.spr)


class Tag(El):
    """Nhãn nhỏ 'THỰC HIỆN BỞI ...'"""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        top = text_sprite(spec.get("top", "THỰC HIỆN BỞI"), size=24, kind="xb", shadow=True)
        main = text_sprite(spec.get("text", ""), size=42, kind="black", color=spec.get("color", "white"))
        img = Image.new("RGBA", (max(top.a.shape[1], main.a.shape[1]), top.a.shape[0] + main.a.shape[0] - 30), (0, 0, 0, 0))
        img.alpha_composite(Image.fromarray(top.a), ((img.width - top.a.shape[1]) // 2, 0))
        img.alpha_composite(Image.fromarray(main.a), ((img.width - main.a.shape[1]) // 2, top.a.shape[0] - 30))
        self.spr = Sprite(pil_to_np(img))

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_out(pin / 0.4)
        blit(f, self.spr.a, sx, sy - 20 * (1 - k), z, k * (1 - pout), spr=self.spr)


ELEMENTS = {"title": Title, "box": Box, "flag": Flag, "photo": Photo, "number": Number, "arrow": Arrow,
            "bars": Bars, "people": People, "stamp": Stamp, "tag": Tag}


# ------------------------------------------------------------------ giọng đọc
async def _tts_stream(text, out, voice, rate):
    import edge_tts
    try:
        com = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    except TypeError:  # edge-tts cũ
        com = edge_tts.Communicate(text, voice, rate=rate)
    words = []
    with open(out, "wb") as fh:
        async for ch in com.stream():
            if ch["type"] == "audio":
                fh.write(ch["data"])
            elif ch["type"] in ("WordBoundary", "SentenceBoundary"):
                words.append((ch["offset"] / 1e7, ch["duration"] / 1e7, ch.get("text", "")))
    return words


def tts_words(text, out, voice, rate):
    for attempt in range(4):
        try:
            words = asyncio.run(_tts_stream(text, out, voice, rate))
            if out.exists() and out.stat().st_size > 1000:
                return words
        except Exception as e:
            print("TTS lỗi, thử lại:", e)
    raise RuntimeError("Không tạo được giọng đọc")


def mp3_to_pcm(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def fake_speech(text):
    """Giọng giả để chạy thử local: ~0.2s mỗi âm tiết."""
    syl = text.split()
    words, t = [], 0.0
    for w in syl:
        d = 0.19 + 0.012 * len(w)
        words.append((t, d, w))
        t += d + (0.25 if w[-1] in ".,:;?!" else 0.02)
    n = int(t * SR)
    tt = np.arange(n) / SR
    pcm = 0.04 * np.sin(2 * np.pi * 180 * tt) * (np.sin(2 * np.pi * 4 * tt) > 0)
    return pcm.astype(np.float32), words


# ------------------------------------------------------------------ beat
def norm(s):
    s = s.lower()
    return re.sub(r"[^\w%,\.]+", " ", s).strip()


class Beat:
    def __init__(self, i, spec, words, speech_dur, images, work):
        self.i, self.spec, self.words, self.images, self.work = i, spec, words, images, work
        self.dur = max(float(spec.get("min_dur", 0)), LEAD + speech_dur + float(spec.get("tail", TAIL)))
        self.text = spec["narration"]
        self.bg = Background(spec.get("bg", {"type": "grid"}), images)
        cams = spec.get("camera") or [{"at": 0, "x": W / 2, "y": H / 2, "z": 1}]
        self.cams = sorted([(self.when(c.get("at", 0)), float(c.get("x", W / 2)), float(c.get("y", H / 2)),
                             float(c.get("z", 1)), float(c.get("move", 0.6))) for c in cams])
        self.drift = float(spec.get("drift", 0.035))
        self.els = []
        for e in spec.get("elements", []):
            self.els.append(ELEMENTS[e["type"]](e, self))
        self.shakes = [el.t0 for el in self.els if isinstance(el, Stamp)]

    def when(self, at):
        """Số giây, hoặc từ khoá trong câu thoại ('0%' / 'Mỹ#2')."""
        if isinstance(at, (int, float)):
            return float(at)
        if at in (None, "start"):
            return 0.0
        if at == "end":
            return self.dur - 0.05
        key, nth = (at.split("#") + ["1"])[:2]
        key = norm(key).split()
        ws = [norm(w[2]) for w in self.words]
        hits = 0
        for i in range(len(ws)):
            if ws[i:i + len(key)] and all(ws[i + j].startswith(key[j]) if i + j < len(ws) else False
                                          for j in range(len(key))):
                hits += 1
                if hits == int(nth):
                    return LEAD + self.words[i][0]
        print(f"  ! không thấy từ khoá '{at}' trong beat {self.i + 1}")
        return 0.0

    def camera(self, t):
        c = self.cams[0]
        x, y, z = c[1], c[2], c[3]
        for a, b in zip(self.cams, self.cams[1:]):
            if t >= b[0]:
                x, y, z = b[1], b[2], b[3]
            elif t > b[0] - b[4]:
                k = e_io((t - (b[0] - b[4])) / b[4])
                x, y, z = lerp(a[1], b[1], k), lerp(a[2], b[2], k), lerp(a[3], b[3], k)
                break
            else:
                break
        z *= 1 + self.drift * t / max(self.dur, 1)
        for st in self.shakes:
            d = t - st
            if 0 <= d < 0.25:
                amp = 14 * (1 - d / 0.25)
                x += amp * math.sin(d * 90)
                y += amp * math.cos(d * 70)
        return x, y, z

    def frame(self, t):
        cam = self.camera(t)
        f = self.bg.render(t, self.dur, cam)
        for el in self.els:
            el.draw(f, t, cam)
        return f

    def sfx(self):
        out = []
        for el in self.els:
            out += el.sfx()
        return out


# ------------------------------------------------------------------ chuyển cảnh
def whip(f, k, direction=-1):
    """k: 0..1 độ dịch (1 = ra hẳn). Nhoè ngang theo tốc độ."""
    dx = direction * W * 0.9 * k
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    g = cv2.warpAffine(f, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=C["bg"])
    blur = int(10 + 150 * math.sin(math.pi * min(1, k * 1.3 + 0.1)))
    return cv2.blur(g, (blur, 1)) if blur > 2 else g


def zoom_tf(f, s, blur):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, s)
    g = cv2.warpAffine(f, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    return cv2.GaussianBlur(g, (0, 0), blur) if blur > 0.3 else g


def apply_transitions(f, fi, nframes, enter, exit_):
    if fi < TRANS_F:
        k = 1 - fi / TRANS_F
        if enter == "whip":
            f = whip(f, e_out(k) * 0.9 if k > 0 else 0, direction=+1)
        elif enter == "zoom":
            f = zoom_tf(f, 1 - 0.25 * k ** 2, 10 * k)
        elif enter == "flash":
            a = k ** 1.5
            f = cv2.addWeighted(f, 1 - a, np.full_like(f, 255), a, 0)
    j = nframes - 1 - fi
    if j < TRANS_F:
        k = 1 - j / TRANS_F
        if exit_ == "whip":
            f = whip(f, k ** 2 * 0.9, direction=-1)
        elif exit_ == "zoom":
            f = zoom_tf(f, 1 + 0.6 * k ** 2, 12 * k ** 2)
        elif exit_ == "flash":
            f = cv2.addWeighted(f, 1 - 0.5 * k ** 2, np.full_like(f, 255), 0.5 * k ** 2, 0)
    return f


# ------------------------------------------------------------------ âm thanh
def synth(kind):
    sr = SR
    rng = np.random.default_rng(abs(hash(kind)) % 1000)
    if kind == "whoosh":
        n = int(0.45 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        env = np.sin(np.pi * np.clip(t / 0.45, 0, 1)) ** 2
        lp = np.convolve(noise, np.ones(18) / 18, "same")
        hp = noise - np.convolve(noise, np.ones(4) / 4, "same")
        mix = lp * (1 - t / 0.45) + hp * 0.5 * (t / 0.45)
        return 0.55 * mix * env
    if kind == "swish":
        n = int(0.25 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        return 0.18 * (noise - np.convolve(noise, np.ones(3) / 3, "same")) * np.sin(np.pi * t / 0.25) ** 2
    if kind == "pop":
        n = int(0.09 * sr)
        t = np.arange(n) / sr
        f = 900 * np.exp(-t * 18) + 420
        return 0.35 * np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 40)
    if kind == "count":
        out = np.zeros(int(0.7 * sr))
        for i in range(9):
            st = int(i * 0.075 * sr)
            n = int(0.03 * sr)
            t = np.arange(n) / sr
            out[st:st + n] += 0.16 * np.sin(2 * np.pi * (1400 + i * 90) * t) * np.exp(-t * 120)
        return out
    if kind == "type":
        out = np.zeros(int(0.6 * sr))
        for i in range(14):
            st = int((i * 0.04 + rng.random() * 0.01) * sr)
            n = int(0.012 * sr)
            out[st:st + n] += 0.12 * rng.standard_normal(n) * np.exp(-np.arange(n) / sr * 300)
        return out
    if kind == "stamp":
        n = int(0.4 * sr)
        t = np.arange(n) / sr
        body = np.sin(2 * np.pi * (55 + 60 * np.exp(-t * 30)) * t) * np.exp(-t * 9)
        hit = rng.standard_normal(n) * np.exp(-t * 60) * 0.5
        return 0.9 * (body + hit)
    if kind == "alert":
        n = int(0.35 * sr)
        t = np.arange(n) / sr
        return 0.18 * np.sign(np.sin(2 * np.pi * 330 * t)) * np.exp(-t * 7) * (t < 0.3)
    return np.zeros(10)


def music_bed(total, bpm=100):
    """Nền nhạc tối giản, căng (tự tổng hợp, không bản quyền)."""
    sr = SR
    n = int(total * sr)
    t = np.arange(n) / sr
    beat = 60 / bpm
    pad = np.zeros(n)
    chords = [(110, 130.8, 164.8), (98, 123.5, 146.8), (87.3, 110, 130.8), (98, 116.5, 146.8)]
    seg = beat * 8
    for i in range(int(total / seg) + 1):
        a, b = int(i * seg * sr), min(n, int((i + 1) * seg * sr))
        if a >= n:
            break
        tt = t[a:b] - i * seg
        env = np.clip(tt / 0.6, 0, 1) * np.clip((seg - tt) / 0.6, 0, 1)
        for fq in chords[i % 4]:
            pad[a:b] += (np.sin(2 * np.pi * fq * tt) + 0.3 * np.sin(2 * np.pi * fq * 2.003 * tt)) * env
    pad *= 0.05
    kick = np.zeros(n)
    k_n = int(0.25 * sr)
    kt = np.arange(k_n) / sr
    k_wave = np.sin(2 * np.pi * (45 + 70 * np.exp(-kt * 25)) * kt) * np.exp(-kt * 14)
    hat_n = int(0.04 * sr)
    rng = np.random.default_rng(3)
    hat = rng.standard_normal(hat_n) * np.exp(-np.arange(hat_n) / sr * 120)
    hat = hat - np.convolve(hat, np.ones(3) / 3, "same")
    i = 0
    while i * beat < total:
        st = int(i * beat * sr)
        e = min(n, st + k_n)
        kick[st:e] += 0.35 * k_wave[:e - st]
        st2 = int((i + 0.5) * beat * sr)
        e2 = min(n, st2 + hat_n)
        if st2 < n:
            kick[st2:e2] += 0.05 * hat[:e2 - st2]
        i += 1
    bed = pad + kick
    fade = np.clip(t / 1.5, 0, 1) * np.clip((total - t) / 2.0, 0, 1)
    return bed * fade


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


# ------------------------------------------------------------------ dựng
def encode_beat(args):
    story, i, info, images, work = args
    spec = story["beats"][i]
    beat = Beat(i, spec, info["words"], info["speech"], images, work)
    nframes = int(round(beat.dur * FPS))
    enter = spec.get("enter", "whip") if i > 0 else spec.get("enter", "none")
    nxt = story["beats"][i + 1].get("enter", "whip") if i + 1 < len(story["beats"]) else "end"
    exit_ = nxt if nxt in ("whip", "zoom", "flash") else "none"
    tmp, out = work / f"beat{i:02d}.tmp.mp4", work / f"beat{i:02d}.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                          "-pix_fmt", "yuv420p", "-r", str(FPS), str(tmp)], stdin=subprocess.PIPE)
    for fi in range(nframes):
        f = beat.frame(fi / FPS)
        if exit_ == "none" and i + 1 == len(story["beats"]) and nframes - fi < 12:
            f = cv2.convertScaleAbs(f, alpha=(nframes - fi) / 12)
        f = apply_transitions(f, fi, nframes, enter, exit_)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg lỗi ở beat {i + 1}")
    tmp.rename(out)
    return i, nframes / FPS, beat.sfx(), enter


def prepare(story, work, images, use_tts=True):
    """Lồng tiếng từng beat -> thời lượng + mốc thời gian từng chữ."""
    voice = story.get("voice") or os.getenv("TTS_VOICE") or "vi-VN-HoaiMyNeural"
    rate = story.get("rate") or "+12%"
    infos = []
    for i, b in enumerate(story["beats"]):
        if use_tts:
            mp3 = work / f"v{i:02d}.mp3"
            words = tts_words(b["narration"], mp3, voice, rate)
            pcm = mp3_to_pcm(mp3)
            if not any(w[2] for w in words):   # không có mốc chữ -> chia đều theo ký tự
                words = []
            if not words:
                toks = b["narration"].split()
                tot = sum(len(x) + 1 for x in toks)
                acc, dur = 0, len(pcm) / SR
                for tk in toks:
                    words.append((dur * acc / tot, dur * len(tk) / tot, tk))
                    acc += len(tk) + 1
        else:
            pcm, words = fake_speech(b["narration"])
        # bỏ khoảng lặng cuối
        nz = np.nonzero(np.abs(pcm) > 0.01)[0]
        speech = (nz[-1] + 1) / SR if len(nz) else len(pcm) / SR
        infos.append({"pcm": pcm[:int(speech * SR) + 1], "words": words, "speech": speech})
        print(f"Beat {i + 1}: {speech:.1f}s – {b['narration'][:50]}")
    return infos


def build(story, work, images, out_path, use_tts=True, workers=2):
    ensure_fonts()
    work = Path(work)
    infos = prepare(story, work, images, use_tts)
    jobs = [(story, i, {"words": infos[i]["words"], "speech": infos[i]["speech"]}, images, work)
            for i in range(len(story["beats"]))]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(encode_beat, jobs)
    else:
        res = [encode_beat(j) for j in jobs]
    res.sort()
    # ghép hình
    (work / "beats.txt").write_text("".join(f"file 'beat{i:02d}.mp4'\n" for i, *_ in res))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "beats.txt",
                    "-c", "copy", "video_only.mp4"], cwd=work, check=True)
    # âm thanh
    total = sum(d for _, d, _, _ in res)
    n = int(total * SR) + SR
    voice = np.zeros(n, np.float32)
    fx = np.zeros(n, np.float32)
    t = 0.0
    cache = {}
    for (i, d, sfx, enter), info in zip(res, infos):
        st = int((t + LEAD) * SR)
        v = info["pcm"]
        voice[st:st + len(v)] += v[:n - st]
        if i > 0 and enter in ("whip", "zoom"):
            w = cache.setdefault("whoosh", synth("whoosh"))
            s0 = max(0, int((t - 0.22) * SR))
            fx[s0:s0 + len(w)] += w[:n - s0]
        if enter == "flash":
            w = cache.setdefault("stamp", synth("stamp")) * 0.5
            s0 = int(t * SR)
            fx[s0:s0 + len(w)] += w[:n - s0]
        for tt, kind in sfx:
            if not kind or tt >= d:
                continue
            w = cache.setdefault(kind, synth(kind))
            s0 = int((t + tt) * SR)
            fx[s0:s0 + len(w)] += w[:n - s0]
        t += d
    vpk = np.max(np.abs(voice)) or 1
    voice = voice / vpk * 0.89
    music = music_bed(total + 1)[:n]
    mix = voice + 0.55 * fx + 0.6 * music
    # nén nhẹ: giảm nhạc khi có giọng (ducking)
    env = np.convolve(np.abs(voice), np.ones(4410) / 4410, "same")
    mix = voice + 0.55 * fx + music * (0.75 - 0.4 * np.clip(env * 12, 0, 1))
    mix = np.tanh(mix * 1.1) * 0.95
    write_wav(work / "mix.wav", mix[:int(total * SR)])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "video_only.mp4", "-i", "mix.wav", "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
                    str(out_path)], cwd=work, check=True)
    return out_path


def collect_images(story, work, gen=None):
    """Tạo ảnh AI cho các khoá trong story['images'] (song song)."""
    items = story.get("images", {})
    paths = {}
    if gen:
        from concurrent.futures import ThreadPoolExecutor

        def job(kv):
            k, prompt = kv
            p = Path(work) / f"img_{k}.jpg"
            return k, (p if gen(prompt, p) else None)
        with ThreadPoolExecutor(max_workers=3) as ex:
            for k, p in ex.map(job, items.items()):
                if p:
                    paths[k] = p
    else:
        for i, k in enumerate(items):
            p = Path(work) / f"img_{k}.png"
            placeholder_image(p, k, i)
            paths[k] = p
    print("Ảnh:", {k: bool(v) for k, v in paths.items()})
    return paths


# ------------------------------------------------------------------ chạy thử local
if __name__ == "__main__":
    story = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    story = story.get("script", story)
    work = Path(os.getenv("WORK", "/tmp/motion_work"))
    work.mkdir(parents=True, exist_ok=True)
    ensure_fonts()
    images = collect_images(story, work)
    if "--stills" in sys.argv:
        times = [float(x) for x in sys.argv[sys.argv.index("--stills") + 1].split(",")]
        infos = prepare(story, work, images, use_tts=False)
        beats, t0 = [], 0.0
        for i, b in enumerate(story["beats"]):
            bt = Beat(i, b, infos[i]["words"], infos[i]["speech"], images, work)
            beats.append((t0, bt))
            t0 += bt.dur
        print(f"Tổng: {t0:.1f}s")
        for T in times:
            for st, bt in beats:
                if st <= T < st + bt.dur:
                    f = bt.frame(T - st)
                    out = work / f"still_{T:05.1f}.jpg"
                    cv2.imwrite(str(out), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    print("->", out)
    elif "--render" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--render") + 1]).resolve()
        build(story, work, images, out, use_tts=False)
        print("Xong:", out)
