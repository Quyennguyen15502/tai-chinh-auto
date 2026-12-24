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
FONT_FILES = {"black": "Mont-Black.ttf", "xbi": "Mont-XBoldItalic.ttf",
              "semi_i": "Mont-SemiItalic.ttf", "xb": "Mont-XBold.ttf", "semi": "Mont-Semi.ttf"}
_GF = "https://github.com/google/fonts/raw/main/ofl/montserrat/"


def fetch(url, dest, tries=4, timeout=90):
    """Tải file có thử lại (mạng runner đôi khi chập chờn)."""
    import requests
    import time
    last = None
    for k in range(tries):
        try:
            with requests.get(url, timeout=timeout, stream=True) as r:
                r.raise_for_status()
                tmp = Path(str(dest) + ".part")
                with open(tmp, "wb") as fh:
                    for ch in r.iter_content(1 << 20):
                        fh.write(ch)
                tmp.rename(dest)
                return True
        except Exception as e:
            last = e
            print(f"  tải lỗi ({k + 1}/{tries}) {url.split('/')[-1]}: {e}")
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"Không tải được {url}: {last}")


NOTO = {"black": "NotoSans-BlackItalic.ttf", "xbi": "NotoSans-ExtraBoldItalic.ttf", "semi_i": "NotoSans-SemiBoldItalic.ttf",
        "xb": "NotoSans-ExtraBold.ttf", "semi": "NotoSans-SemiBold.ttf"}


def ensure_fonts():
    if all((FONT_DIR / f).exists() for f in FONT_FILES.values()):
        return
    try:
        _ensure_montserrat()
    except Exception as e:  # không tải được Montserrat -> dùng Noto Sans có sẵn (đủ dấu tiếng Việt)
        print("Dùng font Noto thay Montserrat:", e)
        import glob as _g
        for k, n in NOTO.items():
            hits = _g.glob(f"/usr/share/fonts/**/{n}", recursive=True) or \
                _g.glob("/usr/share/fonts/**/NotoSans-Bold*.ttf", recursive=True) or \
                _g.glob("/usr/share/fonts/**/DejaVuSans-Bold*.ttf", recursive=True)
            if hits:
                FONT_FILES[k] = hits[0]


def _ensure_montserrat():
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    src = {}
    for name in ("Montserrat-Italic%5Bwght%5D.ttf", "Montserrat%5Bwght%5D.ttf"):
        p = FONT_DIR / name.replace("%5B", "[").replace("%5D", "]")
        if not p.exists():
            fetch(_GF + name, p)
        src["i" if "Italic" in name else "r"] = p
    for key, w, f in [("r", 900, "black"), ("i", 800, "xbi"), ("i", 600, "semi_i"),
                      ("r", 800, "xb"), ("r", 600, "semi")]:
        instantiateVariableFont(TTFont(src[key]), {"wght": w}).save(FONT_DIR / FONT_FILES[f])


_fonts = {}
FSCALE = {"Anton.ttf": 0.82, "Crimson-SBI.ttf": 1.06, "Source-Black.ttf": 1.07, "Source-SB.ttf": 1.07}


def font(kind, size):
    key = (kind, int(size))
    if key not in _fonts:
        f = FONT_FILES.get(kind, FONT_FILES["xbi"])
        k = FSCALE.get(os.path.basename(f), 1.0)          # cân cỡ chữ các font khác Montserrat
        _fonts[key] = ImageFont.truetype(f if f.startswith("/") else str(FONT_DIR / f), max(1, int(size * k)))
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


def ival(v, d=0):
    """Số nguyên an toàn: None / '' / '12px' -> mặc định."""
    x = num(v) if not isinstance(v, (int, float)) else v
    try:
        return int(x) if x is not None else int(d)
    except Exception:
        return int(d)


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


def box_sprite(label, caption="", color="lime", w=None, size=64, fill=None, label_color=None):
    fill = fill or THEME.get("box", (28, 28, 28, 235))
    rad = THEME.get("radius", 18)
    lab = text_sprite(label, size=size, kind="black", color=label_color or color, shadow=False, max_w=w - 60 if w else 820)
    s0 = size
    while w and len(lab.lines) > 2 and size > s0 * 0.62:     # ô hẹp: thu nhỏ nhãn cho vừa tối đa 2 dòng
        size = int(size * 0.9)
        lab = text_sprite(label, size=size, kind="black", color=label_color or color, shadow=False, max_w=w - 60)
    cap = text_sprite(caption, size=int(size * 0.42), kind="semi_i", color="white", shadow=False,
                      max_w=w - 50 if w else 820) if caption else None
    lw = lab.a.shape[1] + 20
    cw = cap.a.shape[1] if cap else 0
    bw = w or int(max(lw, cw) + 50)
    bh = int(lab.a.shape[0] + (cap.a.shape[0] - size * 0.25 if cap else 0) + 30)
    img = Image.new("RGBA", (bw + 24, bh + 24), (0, 0, 0, 0))
    sh = rounded(bw, bh, rad, fill=(0, 0, 0, 160)).filter(ImageFilter.GaussianBlur(9))
    img.alpha_composite(sh, (12, 18))
    img.alpha_composite(rounded(bw, bh, rad, fill=fill, outline=col(color) + (255,), width=5), (12, 12))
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
        self.soft = False
        self.frames = None
        if self.kind == "video":                  # đoạn video thật (Pexels) làm nền, đã tách sẵn thành khung jpg
            d = images.get(spec.get("img"))
            fs = sorted(Path(d).glob("f*.jpg")) if d and Path(d).is_dir() else []
            if len(fs) >= 10:
                self.frames, self._cache = fs, {}
            else:
                self.kind = "grid"
        if self.kind == "paper":                  # nền giấy kem / xanh xám (kiểu Người Quan Sát)
            self.kind, self.img, self.soft = "image", paper_image(spec.get("tone", "cream")), True
        if self.kind == "grid" and THEME.get("pattern", "grid") != "grid":
            self.kind, self.img = "image", pattern_image()

    def _vframe(self, t):
        i = int(t * FPS) % len(self.frames)
        if i not in self._cache:
            if len(self._cache) > 40:
                self._cache.clear()
            im = cv2.cvtColor(cv2.imread(str(self.frames[i])), cv2.COLOR_BGR2RGB)
            if im.shape[1] != W or im.shape[0] != H:
                im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            im = cv2.addWeighted(im, 0.7, g, 0.3, 0)
            self._cache[i] = cv2.convertScaleAbs(im, alpha=max(self.dim, 0.55))
        return self._cache[i]

    def render(self, t, dur, cam):
        cx, cy, z = cam
        if self.kind == "video":
            return cv2.multiply(self._vframe(t), vignette(), scale=1 / 255)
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
        if getattr(self, "soft", False):
            return cv2.addWeighted(f, 0.7, cv2.multiply(f, vignette(), scale=1 / 255), 0.3, 0)
        return cv2.multiply(f, vignette(), scale=1 / 255)


# ------------------------------------------------------------------ phần tử
class El:
    def __init__(self, spec, beat):
        self.s = spec
        self.beat = beat
        self.t0 = beat.when(spec.get("at", 0), spec.get("_auto")) + float(spec.get("dt", 0))
        out = spec.get("out")
        if out in ("end", True):
            # chữ đánh máy: xoá lùi xong ngay trước chuyển cảnh; phần tử khác giữ nguyên để bị "lia" đi cùng cảnh
            typed = spec.get("type") == "title" and theme_anim(spec.get("anim", "type")) == "type"
            self.t1 = beat.dur - beat.tr_out / 2 - 0.06 if typed else None
        else:
            self.t1 = beat.when(out) if out is not None else None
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
                               align=spec.get("align", "center"), upper=spec.get("upper", False),
                               shadow=spec.get("shadow", True))
        self.anim = theme_anim(spec.get("anim", "type"))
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
        elif self.anim == "wipe":
            k = e_out(pin / 0.5)
            a = self.spr.a
            sc = z * self.scale
            if k < 1:
                a = a.copy()
                a[:, int(a.shape[1] * k):, 3] = 0
            blit(f, a, sx, sy, sc, 1 - pout, anchor)
            if k < 0.98:
                h, w = self.spr.a.shape[:2]
                left = sx - w * sc * anchor[0]
                bx = int(left + w * sc * k)
                cv2.rectangle(f, (bx - 4, int(sy - h * sc * 0.36)), (bx + 6, int(sy + h * sc * 0.36)), C["lime"], -1)
        elif self.anim == "mask":
            k = e_out(pin / 0.55)
            a = self.spr.a
            if k < 1:
                h = a.shape[0]
                off = int(h * (1 - k) * 0.85)
                b = np.zeros_like(a)
                b[off:] = a[:h - off]
                a = b
            blit(f, a, sx, sy, z * self.scale, clamp(pin / 0.2) * (1 - pout), anchor)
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
        self.flags = [flag_sprite(k, ival(spec.get("flag_w"), 110)) for k in spec.get("flags", [])]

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
        self.spr = flag_sprite(spec.get("kind", "vn"), ival(spec.get("w"), 220))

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
            raise ValueError(f"thiếu ảnh {spec.get('img')}")   # không vẽ ô màu trống, bỏ phần tử
        self.spr = photo_sprite(path, ival(spec.get("w"), 600), ival(spec.get("h"), 420),
                                spec.get("caption", ""), spec.get("cap_color", "lime"))
        if spec.get("img") in getattr(beat, "ai_keys", ()):  # minh bạch: ảnh do AI tạo
            lab = text_sprite("Ảnh minh họa AI", size=22, kind="semi", shadow=False)
            im = Image.fromarray(self.spr.a)
            bx, by = 30 + 10, 20 + 10 + ival(spec.get("h"), 420) - lab.a.shape[0] - 6
            im.alpha_composite(rounded(lab.a.shape[1] + 4, lab.a.shape[0] - 14, 6, fill=(0, 0, 0, 150)), (bx - 2, by + 7))
            im.alpha_composite(Image.fromarray(lab.a), (bx, by))
            self.spr = Sprite(pil_to_np(im))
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
        v = (num(s["value"]) or 0.0) * e_out(pin / float(s.get("count", 0.9)))
        txt = f"{s.get('prefix', '')}{fmt_num(v, ival(s.get('dec'), 0))}{s.get('suffix', '')}"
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
        raw = [self.s["pts"][0]] + [q for a, q in zip(self.s["pts"], self.s["pts"][1:]) if q != a]
        pts = [self.screen(cam, x, y)[:2] for x, y in raw]
        if len(pts) < 2:
            return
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
            txt = fmt_num(v, ival(s.get("dec"), 1)).rstrip("0").rstrip(",") + s.get("unit", "%")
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
        sz = ival(spec.get("size"), 70)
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
        n, cols = ival(s.get("n"), 10), ival(s.get("cols"), 5)
        sp = float(s.get("spacing", 110))
        rows = math.ceil(n / cols)
        alt_n = ival(s.get("alt_n"), 0)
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
        maxw = W - 100                       # mộc chữ dài: thu nhỏ cho vừa khung
        if im.width > maxw:
            im = im.resize((maxw, int(im.height * maxw / im.width)), Image.LANCZOS)
        self.spr = Sprite(pil_to_np(im))
        half = self.spr.a.shape[1] / 2      # giữ trọn trong khung ngang
        self.x = min(max(self.x, half + 40), W - half - 40)

    def sfx(self):
        return [(self.t0, "stamp")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_out(pin / 0.18)
        blit(f, self.spr.a, sx, sy, z * self.scale * (2.5 - 1.5 * k), clamp(pin / 0.1) * (1 - pout), spr=self.spr)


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


VIVIBE_URL = "https://api.lucylab.io/json-rpc"


def vivibe_tts(text, out, voice_id, speed=1.0):
    """Giọng Vivibe (API JSON-RPC): tạo job -> chờ xong -> tải audio. Lỗi thì trả False để dùng giọng dự phòng."""
    import requests
    import time
    key = os.getenv("VIVIBE_API_KEY", "")
    if not key or not voice_id:
        return False
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        eid = None
        for _try in range(100):                    # Vivibe chỉ cho 1 job cùng lúc -> chờ job trước xong
            r = requests.post(VIVIBE_URL, headers=h, timeout=60, json={
                "method": "ttsLongText", "input": {"text": text, "userVoiceId": voice_id, "speed": float(speed)}})
            js = r.json()
            eid = (js.get("result") or {}).get("projectExportId")
            if eid:
                break
            msg = str(js)
            if "in progress" in msg or "already have" in msg or "rate" in msg.lower():
                time.sleep(4)
                continue
            print("  Vivibe lỗi tạo job:", msg[:200])
            return False
        if not eid:
            print("  Vivibe bận quá lâu")
            return False
        for _ in range(120):                      # tối đa ~4 phút
            time.sleep(2)
            st = requests.post(VIVIBE_URL, headers=h, timeout=30, json={
                "method": "getExportStatus", "input": {"projectExportId": eid}}).json().get("result") or {}
            if st.get("state") == "completed" and st.get("url"):
                a = requests.get(st["url"], timeout=120)
                a.raise_for_status()
                out.write_bytes(a.content)
                return out.stat().st_size > 1000
            if st.get("state") == "failed":
                print("  Vivibe báo lỗi xuất audio")
                return False
        print("  Vivibe quá thời gian chờ")
    except Exception as e:
        print("  Vivibe lỗi:", e)
    return False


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


# ------------------------------------------------------------------ bản đồ
MAP_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson"
MAP_CACHE = Path(os.getenv("MOTION_MAP") or HERE / "assets" / "ne_50m_countries.geojson")
_MAP = None
OCEAN = (12, 17, 24)
LAND = (38, 43, 50)
BORDER = (78, 86, 98)


def merc(lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.clip(np.asarray(lat, dtype=np.float64), -85, 85)
    return lon, -np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


def lon360(lon):
    """Bản đồ lấy Thái Bình Dương làm tâm: kinh độ < -30 cộng thêm 360."""
    return lon + 360 if lon < -30 else lon


def _fake_map():
    """Bản đồ giả để chạy thử khi không tải được dữ liệu."""
    shapes = {"USA": [(235, 49), (293, 45), (280, 25), (262, 26), (243, 32)],
              "VNM": [(102.2, 22.4), (106.7, 22.8), (108.0, 21.5), (106.5, 19.0), (109.2, 15.0),
                      (109.3, 11.5), (105.0, 8.6), (104.5, 10.5), (106.7, 13.5), (105.0, 18.0), (103.0, 21.0)],
              "CHN": [(98, 42), (130, 45), (122, 30), (110, 21), (101, 22)],
              "AUS": [(114, -22), (153, -25), (145, -38), (115, -34)]}
    out = []
    for iso, pts in shapes.items():
        a = np.array(pts, dtype=np.float64)
        x, y = merc(a[:, 0], a[:, 1])
        p = np.stack([x, y], 1)
        out.append((iso, p, (x.min(), y.min(), x.max(), y.max())))
    return out


def load_map():
    global _MAP
    if _MAP is not None:
        return _MAP
    if not MAP_CACHE.exists():
        try:
            MAP_CACHE.parent.mkdir(parents=True, exist_ok=True)
            fetch(MAP_URL, MAP_CACHE)
        except Exception as e:
            print("Không tải được bản đồ, dùng bản đồ giả:", e)
    if not MAP_CACHE.exists():
        _MAP = _fake_map()
        return _MAP
    polys = []
    for f in json.loads(MAP_CACHE.read_text(encoding="utf-8"))["features"]:
        pr = f["properties"]
        iso = pr.get("ADM0_A3") or pr.get("ISO_A3")
        g = f["geometry"]
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            ring = np.array(poly[0], dtype=np.float64)
            lon = ring[:, 0] + (360 if ring[:, 0].mean() < -30 else 0)
            x, y = merc(lon, ring[:, 1])
            polys.append((iso, np.stack([x, y], 1), (x.min(), y.min(), x.max(), y.max())))
    _MAP = polys
    return polys


SAT_URL = os.getenv("SAT_URL") or ("https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/"
                                   "bmng-topography-bathymetry/december/world.topo.bathy.200412.3x21600x10800.jpg")
SAT_SRC = Path(os.getenv("SAT_SRC") or HERE / "assets" / "bluemarble.jpg")
SAT_LEVELS = 5
_SAT = {}


def sat_dir():
    return Path(os.getenv("SAT_CACHE") or HERE / "assets" / "sat")


def build_satellite(story):
    """Chuẩn bị ảnh vệ tinh NASA Blue Marble (miễn phí bản quyền) đã chiếu Mercator cho vùng bản đồ cần dùng.
    Lưu thành nhiều mức thu nhỏ (.npy) để các tiến trình con đọc chung qua memmap."""
    beats = [b for b in story["beats"] if b.get("kind") == "map"]
    if not beats:
        return False
    lons, lats = [], []
    for b in beats:
        for p in (b.get("from"), b.get("to"), b.get("focus")):
            if p:
                lons.append(lon360(p["lon"]))
                lats.append(p["lat"])
    lon0, lon1 = -29.0, 329.0                  # phủ toàn cầu: góc nhìn xa + máy quay nghiêng không lộ mép
    lat0, lat1 = -70.0, 84.0                   # đủ cao để khung dọc không lộ mép ảnh khi lùi xa
    d = sat_dir()
    meta_p = d / "meta.json"
    key = [round(lon0, 1), round(lon1, 1), round(lat0, 1), round(lat1, 1)]
    if meta_p.exists() and json.loads(meta_p.read_text()).get("key") == key:
        return True
    try:
        if not SAT_SRC.exists():
            SAT_SRC.parent.mkdir(parents=True, exist_ok=True)
            print("Tải ảnh vệ tinh NASA Blue Marble...")
            fetch(SAT_URL, SAT_SRC, timeout=300)
        src = cv2.imread(str(SAT_SRC), cv2.IMREAD_COLOR)
        if src is None:
            raise RuntimeError("không đọc được ảnh vệ tinh")
        src = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    except Exception as e:
        print("Không có ảnh vệ tinh, dùng bản đồ vector:", e)
        return False
    R = min(40.0, src.shape[1] / 360.0)        # điểm ảnh / độ (giới hạn để vừa bộ nhớ)
    if src.shape[1] / 360.0 > R:
        src = cv2.resize(src, (int(360 * R), int(180 * R)), interpolation=cv2.INTER_AREA)
    sh, sw = src.shape[:2]
    ppd = sw / 360.0
    _, my0 = merc(0, lat1)
    _, my1 = merc(0, lat0)
    my0, my1 = float(my0), float(my1)
    ow, oh = int((lon1 - lon0) * R), int((my1 - my0) * R)
    xs = lon0 + (np.arange(ow) + 0.5) / R
    cols = (((xs + 180.0) % 360.0) * ppd).astype(np.int64) % sw
    ys = my0 + (np.arange(oh) + 0.5) / R
    lat = np.degrees(2 * np.arctan(np.exp(np.radians(-ys))) - np.pi / 2)
    rows = np.clip(((90.0 - lat) * ppd).astype(np.int64), 0, sh - 1)
    img = src[rows[:, None], cols[None, :]]
    del src
    # chỉnh màu kiểu "ảnh vệ tinh tình báo": tối, giảm bão hoà, ngả xanh lạnh
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    img = cv2.addWeighted(img, 0.7, gray, 0.3, 0)
    img = cv2.convertScaleAbs(img, alpha=0.62, beta=-6)
    img = cv2.add(img, np.full_like(img, (0, 4, 10)))
    d.mkdir(parents=True, exist_ok=True)
    for lv in range(SAT_LEVELS):
        np.save(d / f"L{lv}.npy", img)
        if lv + 1 < SAT_LEVELS:
            img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    meta_p.write_text(json.dumps({"key": key, "lon0": lon0, "my0": my0, "R": R}))
    print(f"Ảnh vệ tinh: {ow}x{oh}px, {R:.0f} px/độ, kinh độ {lon0:.0f}..{lon1:.0f}")
    return True


def tile_url():
    """Nguồn ảnh vệ tinh độ phân giải cao (tới mức phố). Mapbox cần MAPBOX_TOKEN; hoặc MAP_TILE_URL tuỳ chọn."""
    tok = os.getenv("MAPBOX_TOKEN", "").strip()
    if tok:
        return ("https://api.mapbox.com/styles/v1/mapbox/satellite-v9/tiles/256/{z}/{x}/{y}@2x?access_token=" + tok,
                "© Mapbox © Maxar")
    u = os.getenv("MAP_TILE_URL", "").strip()
    return (u, os.getenv("MAP_TILE_CREDIT", "")) if u else (None, "")


DIVE_LAYERS = ((6, 8), (8, 8), (10, 8), (12, 8), (14, 8))   # (mức zoom, số ô mỗi chiều): mỗi tầng nét gấp 4 tầng trước
TS = 512                                          # ô @2x: 512px cho cùng vùng của ô 256px -> nét gấp đôi


def _grade_sat(img):
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    img = cv2.addWeighted(img, 0.45, gray, 0.55, 0)            # gần đen trắng như kênh mẫu, vẫn thấy rõ đường phố
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(lab[..., 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    img = cv2.convertScaleAbs(img, alpha=0.95, beta=4)
    soft = cv2.GaussianBlur(img, (0, 0), 1.2)                   # làm nét nhẹ (unsharp) cho rõ mái nhà, đường phố
    return cv2.addWeighted(img, 1.45, soft, -0.45, 0)


def fix_place(p):
    """AI hay ghi nơi xảy ra là cả 'Việt Nam' -> đổi về Hà Nội (thủ đô) để camera có chỗ lao vào."""
    if not isinstance(p, dict):
        return p
    nm = str(p.get("name", "")).strip().lower()
    lo, la = num(p.get("lon")), num(p.get("lat"))
    generic = nm in ("việt nam", "viet nam", "vietnam", "vn", "cả nước", "toàn quốc")
    if lo is not None and la is not None and abs(la - 16) < 1.2 and abs(lo - 108) < 1.2:
        generic = True
    if generic:
        return {"name": "HÀ NỘI", "lon": 105.8542, "lat": 21.0285}
    return p


def fetch_detail(story):
    """Tải ảnh vệ tinh nét cao quanh điểm 'lặn' của mỗi cảnh bản đồ (kiểu Google Earth bổ nhào xuống phố)."""
    url, credit = tile_url()
    meta_p = sat_dir() / "meta.json"
    if meta_p.exists():                      # xoá lớp nét cao của lần chạy trước
        m0 = json.loads(meta_p.read_text())
        if m0.get("details"):
            m0["details"] = []
            meta_p.write_text(json.dumps(m0))
            _SAT.clear()
    if not url:
        return False
    import requests
    from concurrent.futures import ThreadPoolExecutor
    d = sat_dir()
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("D*_*.npy"):            # dọn lớp nét cao cũ, tránh phình bộ nhớ đệm
        try:
            old.unlink()
        except Exception:
            pass
    details = []
    for bi, b in enumerate(story["beats"]):
        if b.get("kind") != "map" or b.get("dive") is False:
            continue
        p = b.get("dive") if isinstance(b.get("dive"), dict) else None
        p = p or fix_place(b.get("place")) or b.get("to") or {"lon": 106.70, "lat": 10.78}
        lon, lat = num(p.get("lon")), num(p.get("lat"))
        if lon is None or lat is None:
            continue
        ok_layers = 0
        for Z, n in DIVE_LAYERS:
            N = 2 ** Z
            gx = (lon + 180.0) / 360.0 * N
            gy = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * N
            tx0, ty0 = int(gx - n / 2), int(gy - n / 2)
            mos = np.full((n * TS, n * TS, 3), 40, np.uint8)
            valid = np.zeros((n * TS, n * TS), np.uint8)

            def get(ij):
                i, j = ij
                u = url.replace("{z}", str(Z)).replace("{x}", str((tx0 + i) % N)).replace("{y}", str(ty0 + j))
                for _ in range(3):
                    try:
                        r = requests.get(u, timeout=20, headers={"User-Agent": "tai-chinh-auto"})
                        if r.ok and len(r.content) > 500:
                            a = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                            if a is not None:
                                if a.shape[0] != TS:
                                    a = cv2.resize(a, (TS, TS), interpolation=cv2.INTER_CUBIC)
                                return i, j, cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
                    except Exception:
                        pass
                return i, j, None
            got = 0
            with ThreadPoolExecutor(max_workers=12) as ex:
                for i, j, a in ex.map(get, [(i, j) for i in range(n) for j in range(n)]):
                    if a is not None:
                        mos[j * TS:(j + 1) * TS, i * TS:(i + 1) * TS] = a
                        valid[j * TS:(j + 1) * TS, i * TS:(i + 1) * TS] = 255
                        got += 1
            if got < n * n * 0.8:
                print(f"  ảnh vệ tinh nét cao Z{Z}: chỉ tải được {got}/{n * n} ô, bỏ")
                continue
            mos = _grade_sat(mos)
            R = N * TS / 360.0                     # điểm ảnh / độ
            fn = f"D{bi}_{Z}"
            lv, vm = mos, valid
            for k in range(3):
                np.save(d / f"{fn}_{k}.npy", lv)
                np.save(d / f"{fn}_m{k}.npy", vm)
                lv = cv2.resize(lv, (lv.shape[1] // 2, lv.shape[0] // 2), interpolation=cv2.INTER_AREA)
                vm = cv2.resize(vm, (vm.shape[1] // 2, vm.shape[0] // 2), interpolation=cv2.INTER_AREA)
            details.append({"file": fn, "lon0": tx0 * 360.0 / N - 180.0, "my0": (ty0 - N / 2) * 360.0 / N,
                            "R": R, "w": n * TS, "h": n * TS})
            ok_layers += 1
        if ok_layers >= 3:
            b["_dive"] = {"lon": lon, "lat": lat, "name": p.get("name", "")}
    meta_p = d / "meta.json"
    m = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    m["details"], m["credit"] = details, credit
    meta_p.write_text(json.dumps(m))
    _SAT.clear()
    print(f"Ảnh vệ tinh nét cao: {len(details)} lớp")
    return bool(details)


def load_satellite():
    if "levels" in _SAT:
        return _SAT
    d = sat_dir()
    if not (d / "meta.json").exists():
        _SAT["levels"] = None
        return _SAT
    m = json.loads((d / "meta.json").read_text())
    _SAT.update(m)
    _SAT["levels"] = [np.load(d / f"L{lv}.npy", mmap_mode="r") for lv in range(SAT_LEVELS)]
    dets = []
    for dt_ in m.get("details", []):
        try:
            dt_ = dict(dt_, lv=[np.load(d / f"{dt_['file']}_{k}.npy", mmap_mode="r") for k in range(3)])
            try:
                dt_["vm"] = [np.load(d / f"{dt_['file']}_m{k}.npy", mmap_mode="r") for k in range(3)]
            except Exception:
                dt_["vm"] = None
            dets.append(dt_)
        except Exception:
            pass
    _SAT["details"] = sorted(dets, key=lambda q: q["R"])
    return _SAT


class MapBG:
    """Nền bản đồ: ảnh vệ tinh NASA (nếu có) + biên giới + viền phát sáng; camera bay theo kinh/vĩ độ."""

    def __init__(self, spec, beat):
        self.polys = load_map()
        self.sat = load_satellite()
        self.hl = set(spec.get("highlight", []))
        self.flat = bool(spec.get("flat"))                 # bản đồ phẳng: đất xám, nước được nhấn tô cam đặc
        self.rot = spec.get("rot", [-9.0, -3.0])          # độ nghiêng máy quay: đầu cảnh -> cuối cảnh
        self.dur = max(beat.dur, 1.0)
        self.hl_at = beat.when(spec.get("outline_at", {"auto": 0.02}), 0.02)
        self.flagfill = {iso: flag_image(iso) for iso in self.hl if iso != "VNM"} if spec.get("flag_fill", True) else {}
        self.flagfill = {k: v for k, v in self.flagfill.items() if v is not None}
        self.keys = []
        for k in spec["camera"]:
            x, y = merc(lon360(k["lon"]), k["lat"])
            self.keys.append((beat.when(k.get("at", 0), k.get("_auto")), float(x), float(y),
                              math.log(float(k.get("z", 10))), float(k.get("move", 0.85))))
        self.keys.sort()
        rng = np.random.default_rng(11)
        g = rng.normal(0, 1, (H // 4, W // 4)).astype(np.float32)
        g = cv2.resize(cv2.GaussianBlur(g, (0, 0), 1.2), (W, H))
        self.grain = np.clip(g * 3, -6, 6).astype(np.int16)

    def _lz(self, t):
        c = self.keys[0]
        x, y, lz, t_last = c[1], c[2], c[3], c[0]
        for a, b in zip(self.keys, self.keys[1:]):
            if t >= b[0]:
                x, y, lz, t_last = b[1], b[2], b[3], b[0]
            elif t > b[0] - b[4]:
                u = clamp((t - (b[0] - b[4])) / b[4])
                k = e_io(u)
                kz = u ** 5 * 16 if u < 0.5 else 1 - (-2 * u + 2) ** 5 / 2      # quint: lao nhanh ở giữa
                return lerp(a[1], b[1], k), lerp(a[2], b[2], k), lerp(a[3], b[3], kz)
            else:
                break
        return x, y, lz + 0.05 * max(0.0, t - t_last)                         # sau đó đẩy vào chậm liên tục

    def cam(self, t):
        x, y, lz = self._lz(t)
        return x, y, math.exp(lz)

    def angle(self, t):
        return math.radians(lerp(self.rot[0], self.rot[1], e_io(clamp(t / self.dur))))

    def _rot(self, t):
        a = self.angle(t)
        return math.cos(a), math.sin(a)

    def xy(self, lon, lat, t):
        cx, cy, z = self.cam(t)
        x, y = merc(lon360(lon), lat)
        dx, dy = (float(x) - cx) * z, (float(y) - cy) * z
        c, s_ = self._rot(t)
        return dx * c - dy * s_ + W / 2, dx * s_ + dy * c + H / 2, z

    def satellite(self, cx, cy, z, t=0.0):
        S = self.sat
        lv = 0
        while lv + 1 < SAT_LEVELS and z / (S["R"] / 2 ** (lv + 1)) <= 1.0:   # mức nhỏ nhất vẫn đủ nét
            lv += 1
        img = S["levels"][lv]
        R = S["R"] / 2 ** lv
        s = z / R
        pcx, pcy = (cx - S["lon0"]) * R, (cy - S["my0"]) * R
        hw = hh = math.hypot(W, H) / 2 / s + 4          # đủ rộng khi xoay
        x0, x1 = int(max(0, pcx - hw)), int(min(img.shape[1], pcx + hw + 1))
        y0, y1 = int(max(0, pcy - hh)), int(min(img.shape[0], pcy + hh + 1))
        if x1 <= x0 or y1 <= y0:
            f = np.empty((H, W, 3), np.uint8)
            f[:] = OCEAN
            return f
        roi = np.ascontiguousarray(img[y0:y1, x0:x1])
        c, sn = self._rot(t)
        M0 = np.array([[s, 0, (x0 - pcx) * s], [0, s, (y0 - pcy) * s], [0, 0, 1]], np.float64)
        R = np.array([[c, -sn, W / 2], [sn, c, H / 2], [0, 0, 1]], np.float64)
        M = (R @ M0)[:2].astype(np.float32)
        f = cv2.warpAffine(roi, M, (W, H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=OCEAN)
        self.detail_on = False
        for dt_ in S.get("details") or []:           # phủ dần các lớp nét cao khi camera lao xuống phố
            if dt_["R"] <= S["R"] * 1.5 or z * dt_["w"] / dt_["R"] < W * 0.35:
                continue
            k = 0
            while k < 2 and z / (dt_["R"] / 2 ** (k + 1)) <= 1.0:
                k += 1
            img2 = dt_["lv"][k]
            Rd = dt_["R"] / 2 ** k
            sd = z / Rd
            px, py = (cx - dt_["lon0"]) * Rd, (cy - dt_["my0"]) * Rd
            if px < -hw * sd or py < -hh * sd or px > img2.shape[1] + hw * sd or py > img2.shape[0] + hh * sd:
                continue
            Md = (R @ np.array([[sd, 0, -px * sd], [0, sd, -py * sd], [0, 0, 1]], np.float64))[:2].astype(np.float32)
            lay = cv2.warpAffine(np.ascontiguousarray(img2), Md, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            if not hasattr(self, "_dmask"):
                self._dmask = {}
            key = (dt_["file"], k)
            if key not in self._dmask:
                h2, w2 = img2.shape[:2]
                mk = np.zeros((h2, w2), np.uint8)
                e = max(8, w2 // 14)
                mk[e:h2 - e, e:w2 - e] = 255
                if dt_.get("vm") is not None:             # ô ảnh tải hỏng -> không phủ (tránh mảng đen)
                    vmk = cv2.erode(np.ascontiguousarray(dt_["vm"][k]), np.ones((9, 9), np.uint8))
                    mk = cv2.min(mk, vmk)
                self._dmask[key] = cv2.GaussianBlur(mk, (0, 0), e / 2.5)
            al = cv2.warpAffine(self._dmask[key], Md, (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            fade = clamp((z * dt_["w"] / dt_["R"] / W - 0.35) / 0.5)      # hiện dần khi lớp đủ lớn trên màn hình
            a3 = (al.astype(np.float32) * (fade / 255.0))[..., None]
            f = (f * (1 - a3) + lay * a3).astype(np.uint8)
            self.detail_on = self.detail_on or fade > 0.3
        return f

    def render(self, t, dur, _cam):
        cx, cy, z = self.cam(t)
        sat = self.sat.get("levels") is not None and not self.flat
        if sat:
            f = self.satellite(cx, cy, z, t)
            g = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            f = cv2.addWeighted(g, 0.8, f, 0.2, 0)                  # vệ tinh tối, gần đen trắng như kênh mẫu
            f = cv2.LUT(f, _dark_lut())
        else:
            f = np.empty((H, W, 3), np.uint8)
            f[:] = (17, 17, 19) if self.flat else OCEAN
        rr = math.hypot(W, H) / 2 / z
        x0, x1 = cx - rr, cx + rr
        y0, y1 = cy - rr, cy + rr
        c_, s_ = self._rot(t)
        land, hls = [], []
        polys = self.polys if z < 700 else []        # xuống tới mức phố: bỏ đường biên thô
        for iso, pts, (bx0, by0, bx1, by1) in polys:
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
                continue
            if (bx1 - bx0) * z < 1.5 and (by1 - by0) * z < 1.5:
                continue
            dx = (pts[:, 0] - cx) * z
            dy = (pts[:, 1] - cy) * z
            sp = np.empty(pts.shape, np.int32)
            sp[:, 0] = (dx * c_ - dy * s_ + W / 2) * 4
            sp[:, 1] = (dx * s_ + dy * c_ + H / 2) * 4
            land.append(sp)
            if iso in self.hl:
                hls.append((iso, sp))
        if land:
            if sat:   # biên giới mảnh, trắng mờ trên nền vệ tinh
                ov = f.copy()
                cv2.polylines(ov, land, True, (235, 240, 245), 1, cv2.LINE_AA, shift=2)
                cv2.addWeighted(ov, 0.35, f, 0.65, 0, f)
            elif self.flat:
                cv2.fillPoly(f, land, (52, 52, 55), cv2.LINE_AA, shift=2)
                cv2.polylines(f, land, True, (78, 78, 82), 1, cv2.LINE_AA, shift=2)
            else:
                cv2.fillPoly(f, land, LAND, cv2.LINE_AA, shift=2)
                cv2.polylines(f, land, True, BORDER, 1, cv2.LINE_AA, shift=2)
        prog = clamp((t - self.hl_at) / 1.1)                         # viền tự vẽ dần
        ofade = clamp((95.0 - z) / 55.0)        # xuống tới thành phố: đường biên thô (1:50 triệu) mờ dần, tránh vệt lệch
        if hls and prog > 0 and ofade > 0:
            f0 = f.copy()
            flag_polys = [(iso, sp) for iso, sp in hls if iso in self.flagfill]
            lime_polys = [sp for iso, sp in hls if iso not in self.flagfill]
            for iso, sp in flag_polys:                                  # nước ngoài: phủ cờ + bóng nổi 3D
                k = clamp((prog - 0.55) / 0.45)
                if k > 0:
                    self._flag_fill(f, iso, sp, k)
            part = []
            for sp in [sp for _, sp in hls]:
                n = max(2, int(len(sp) * e_io(prog)))
                part.append(sp[:n])
            if lime_polys and prog > 0.6:
                ov = f.copy()
                cv2.fillPoly(ov, lime_polys, C["lime"], cv2.LINE_AA, shift=2)
                a = (0.96 if self.flat else 0.08) * clamp((prog - 0.6) / 0.4)
                cv2.addWeighted(ov, a, f, 1 - a, 0, f)
            glow = np.zeros((H // 4, W // 4, 3), np.uint8)
            for (iso, _), pp in zip(hls, part):
                gc = (200, 200, 200) if iso in self.flagfill else C["lime"]
                cv2.polylines(glow, [pp // 4], prog >= 1, gc, 3, cv2.LINE_AA, shift=2)
            glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 3), (W, H), interpolation=cv2.INTER_LINEAR)
            f = cv2.addWeighted(f, 1.0, glow, 0.9, 0)
            for (iso, _), pp in zip(hls, part):
                colr = (245, 245, 245) if iso in self.flagfill else C["lime"]
                cv2.polylines(f, [pp], prog >= 1, colr, 3 if z > 20 else 2, cv2.LINE_AA, shift=2)
            if ofade < 1:
                f = cv2.addWeighted(f, ofade, f0, 1 - ofade, 0)
        f = np.clip(f.astype(np.int16) + self.grain[..., None], 0, 255).astype(np.uint8)
        if getattr(self, "detail_on", False) and self.sat.get("credit"):
            cv2.putText(f, self.sat["credit"], (24, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1,
                        cv2.LINE_AA)
        dt = 1 / 30
        speed = abs(self._lz(t + dt)[2] - self._lz(t - dt)[2]) / (2 * dt)
        f = zoom_blur(f, clamp(speed / 5.0))                           # vệt mờ phóng xạ khi lao nhanh
        return cv2.multiply(f, vignette(), scale=1 / 255)

    def _flag_fill(self, f, iso, sp, k):
        xs, ys = sp[:, 0] / 4, sp[:, 1] / 4
        ox, oy = math.floor(xs.min()), math.floor(ys.min())
        ex, ey = math.ceil(xs.max()) + 1, math.ceil(ys.max()) + 1
        bx0, by0, bx1, by1 = max(0, ox), max(0, oy), min(W, ex), min(H, ey)
        if bx1 - bx0 < 4 or by1 - by0 < 4:
            return
        fw, fh = ex - ox, ey - oy
        if fw > 6000 or fh > 6000:
            return
        flag = cv2.resize(self.flagfill[iso], (fw, fh), interpolation=cv2.INTER_AREA)
        sh = np.zeros((H, W), np.uint8)                                # bóng đổ (khối nổi)
        cv2.fillPoly(sh, [sp + np.array([0, 14 * 4], np.int32)], 255, cv2.LINE_AA, shift=2)
        roi = f[sh > 0]
        f[sh > 0] = (roi * (1 - 0.55 * k)).astype(np.uint8)
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [sp], 255, cv2.LINE_AA, shift=2)
        sub = mask[by0:by1, bx0:bx1]
        fl = flag[by0 - oy:by1 - oy, bx0 - ox:bx1 - ox]
        if fl.shape[:2] != sub.shape:
            return
        a = (sub.astype(np.float32) / 255 * 0.92 * k)[..., None]
        reg = f[by0:by1, bx0:bx1].astype(np.float32)
        f[by0:by1, bx0:bx1] = (reg * (1 - a) + fl.astype(np.float32) * a).astype(np.uint8)


_DLUT = {}


def _dark_lut():
    if "l" not in _DLUT:
        x = np.arange(256, dtype=np.float32) / 255
        y = np.clip((x ** 1.15) * 0.78 + 0.035, 0, 1)
        _DLUT["l"] = np.repeat((y * 255).astype(np.uint8)[None, :, None], 3, axis=2)
    return _DLUT["l"]


def zoom_blur(f, s):
    """Mờ phóng xạ từ tâm (khi camera lao nhanh): trộn vài bản phóng to dần, làm ở 1/2 độ phân giải."""
    if s < 0.06:
        return f
    sm = cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    acc = sm.astype(np.float32)
    n = 6
    for i in range(1, n):
        sc = 1 + 0.045 * s * i
        M = cv2.getRotationMatrix2D((W / 4, H / 4), 0, sc)
        acc += cv2.warpAffine(sm, M, (W // 2, H // 2), borderMode=cv2.BORDER_REFLECT)
    bl = cv2.resize((acc / n).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(f, 1 - min(1.0, s * 1.1), bl, min(1.0, s * 1.1), 0)


ISO2 = {"USA": "us", "CHN": "cn", "JPN": "jp", "KOR": "kr", "PRK": "kp", "RUS": "ru", "IND": "in", "THA": "th",
        "VNM": "vn", "GBR": "gb", "FRA": "fr", "DEU": "de", "AUS": "au", "CAN": "ca", "MEX": "mx", "BRA": "br",
        "SAU": "sa", "IRN": "ir", "ISR": "il", "UKR": "ua", "TWN": "tw", "SGP": "sg", "IDN": "id", "MYS": "my",
        "PHL": "ph", "LAO": "la", "KHM": "kh", "MMR": "mm", "GRL": "gl", "DNK": "dk", "EGY": "eg", "TUR": "tr",
        "ITA": "it", "ESP": "es", "NLD": "nl", "CHE": "ch", "ARE": "ae", "KWT": "kw", "QAT": "qa", "IRQ": "iq",
        "VEN": "ve", "ARG": "ar", "NGA": "ng", "ZAF": "za", "PAK": "pk", "BGD": "bd", "NZL": "nz", "NOR": "no",
        "SWE": "se", "FIN": "fi", "POL": "pl", "BEL": "be", "AUT": "at", "PRT": "pt", "GRC": "gr", "CHL": "cl",
        "COL": "co", "PER": "pe", "KAZ": "kz", "MNG": "mn"}
_FLAGS = {}


def flag_image(iso):
    """Ảnh cờ RGB để phủ lên lãnh thổ (flagcdn); lỗi thì vẽ tay cờ Mỹ/Việt Nam."""
    if iso in _FLAGS:
        return _FLAGS[iso]
    cc = ISO2.get(iso)
    img = None
    if cc:
        p = HERE / "assets" / "flags" / f"{cc}.png"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                fetch(f"https://flagcdn.com/w1280/{cc}.png", p, tries=2)
            img = np.array(Image.open(p).convert("RGB"))
        except Exception as e:
            print("  cờ", cc, e)
            if cc in ("us", "vn"):
                img = cv2.resize(flag_sprite(cc, 900).a[15:-15, 15:-15, :3], (1200, 800))
    _FLAGS[iso] = img
    return img


PIN_IMG = {}


def pin_sprite(color="red", size=34):
    k = (color, size)
    if k not in PIN_IMG:
        ss = 4
        w, h = size * ss, int(size * 1.35 * ss)
        img = Image.new("RGBA", (w + 8 * ss, h + 8 * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        r = w / 2
        cx, cy = img.width / 2, r + 2 * ss
        d.ellipse((cx - r + 6, cy - r + 10, cx + r + 6, cy + r + 10), fill=(0, 0, 0, 110))
        d.polygon([(cx - r * 0.72, cy + r * 0.55), (cx + r * 0.72, cy + r * 0.55), (cx, cy + h - r)],
                  fill=col(color) + (255,))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col(color) + (255,))
        d.ellipse((cx - r * 0.38, cy - r * 0.38, cx + r * 0.38, cy + r * 0.38), fill=(255, 255, 255, 255))
        img = img.resize((img.width // ss, img.height // ss), Image.LANCZOS)
        PIN_IMG[k] = pil_to_np(img)
    return PIN_IMG[k]


class Cluster(El):
    """Cụm ghim đỏ dày đặc quanh 1 điểm + vòng tròn trắng + nhãn (như 'Cụm trung tâm MIỀN BẮC')."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        rng = np.random.default_rng(int(abs(spec["lon"] * 100 + spec["lat"] * 10)) % 9999)
        n = ival(spec.get("n"), 16)
        sp = float(spec.get("spread", 0.5))
        self.pts = [(spec["lon"] + rng.normal(0, sp * 0.45), spec["lat"] + rng.normal(0, sp * 0.45)) for _ in range(n)]
        self.delays = sorted(rng.uniform(0, 0.9, n))
        self.color = spec.get("color", "red")
        self.ring = spec.get("ring", True)
        self.lab = text_sprite(spec["label"], size=ival(spec.get("size"), 44), kind="xbi", color="white",
                               max_w=600, shadow=True) if spec.get("label") else None

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        bg = self.beat.bg
        if not isinstance(bg, MapBG):
            return
        al = 1 - pout
        pimg = pin_sprite(self.color, 30)
        cx, cy, z = bg.xy(self.s["lon"], self.s["lat"], t)
        for (lo, la), d in zip(self.pts, self.delays):
            k = pin - d
            if k <= 0:
                continue
            x, y, _ = bg.xy(lo, la, t)
            if -60 < x < W + 60 and -60 < y < H + 60:
                s = 0.6 + 0.4 * e_back(clamp(k / 0.3))
                blit(f, pimg, x, y, s, al * clamp(k / 0.12), anchor=(0.5, 0.92))
        if self.ring:
            k = clamp((pin - 0.8) / 0.35)
            if k > 0:
                r = int(max(60, float(self.s.get("spread", 0.5)) * z * 1.25) * (0.7 + 0.3 * e_out(k)))
                ov = f.copy()
                cv2.circle(ov, (int(cx), int(cy)), r, (245, 245, 245), 6, cv2.LINE_AA)
                cv2.addWeighted(ov, al * k, f, 1 - al * k, 0, f)
                if self.lab is not None:
                    blit(f, self.lab.a, cx, cy - r - self.lab.a.shape[0] / 2 + 6, 1.0, al * k)


def tag_sprite(text, size=40, color="lime"):
    t = text_sprite(text, size=size, kind="xb", color="white", shadow=False, max_w=700)
    tw, th = t.a.shape[1], t.a.shape[0]
    img = Image.new("RGBA", (tw + 30, th + 10), (0, 0, 0, 0))
    img.alpha_composite(rounded(tw + 10, th - int(size * 0.4), 10, fill=(10, 10, 10, 225)), (10, int(size * 0.25)))
    img.alpha_composite(rounded(8, th - int(size * 0.4), 3, fill=col(color) + (255,)), (10, int(size * 0.25)))
    img.alpha_composite(Image.fromarray(t.a), (18, 3))
    return Sprite(pil_to_np(img))


class MapEl(El):
    def lonlat(self, t):
        bg = self.beat.bg
        if isinstance(bg, MapBG):
            return bg.xy(self.s["lon"], self.s["lat"], t)
        return W / 2, H / 2, 1


class Pin(MapEl):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.c = col(spec.get("color", "lime"))
        self.tag = tag_sprite(spec["label"], spec.get("size", 40), spec.get("color", "lime")) if spec.get("label") else None

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, _ = self.lonlat(t)
        if not (-200 < sx < W + 200 and -200 < sy < H + 200):
            return
        al = clamp(pin / 0.2) * (1 - pout)
        ov = f.copy()
        for ph0 in (0, 0.5):
            ph = (pin * 0.8 + ph0) % 1
            cv2.circle(ov, (int(sx), int(sy)), int(12 + 70 * ph), self.c, 3, cv2.LINE_AA)
            cv2.addWeighted(ov, al * (1 - ph) * 0.8, f, 1 - al * (1 - ph) * 0.8, 0, f)
            ov = f.copy()
        k = e_back(pin / 0.35)
        cv2.circle(f, (int(sx), int(sy)), max(1, int(13 * k)), self.c, -1, cv2.LINE_AA)
        cv2.circle(f, (int(sx), int(sy)), max(1, int(13 * k)), (255, 255, 255), 3, cv2.LINE_AA)
        if self.tag:
            k2 = e_back((pin - 0.15) / 0.35)
            blit(f, self.tag.a, sx, sy - 34 - self.tag.a.shape[0] / 2, k2, al * clamp(k2 * 3), spr=self.tag)


class MapLabel(MapEl):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.spr = text_sprite(spec["text"], size=spec.get("size", 48), kind=spec.get("font", "black"),
                               color=spec.get("color", "white"), shadow=True)

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.lonlat(t)
        if self.s.get("min_z") and z < self.s["min_z"]:
            return
        if self.s.get("dot"):
            cv2.circle(f, (int(sx), int(sy)), 7, col(self.s.get("color", "white")), -1, cv2.LINE_AA)
            sx += self.spr.a.shape[1] / 2 + 6
        k = e_out(pin / 0.5)
        blit(f, self.spr.a, sx, sy + 15 * (1 - k), 1, k * (1 - pout), spr=self.spr)


class Route(El):
    """Đường bay cong (nét đứt) nối 2 điểm trên bản đồ."""

    def sfx(self):
        return [(self.t0, "whoosh")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        bg = self.beat.bg
        if not isinstance(bg, MapBG) or bg.cam(t)[2] > 300:     # đã lặn xuống phố: ẩn đường bay
            return
        p = e_io(pin / float(self.s.get("dur", 1.6)))
        (ax, ay), (bx, by) = [tuple(map(float, merc(lon360(q[0]), q[1]))) for q in (self.s["a"], self.s["b"])]
        mx, my = (ax + bx) / 2, (ay + by) / 2 - 0.22 * math.hypot(bx - ax, by - ay)
        n = 160
        u = np.linspace(0, p, max(2, int(n * p)))
        xs = (1 - u) ** 2 * ax + 2 * (1 - u) * u * mx + u ** 2 * bx
        ys = (1 - u) ** 2 * ay + 2 * (1 - u) * u * my + u ** 2 * by
        cx, cy, z = bg.cam(t)
        pts = np.stack([(xs - cx) * z + W / 2, (ys - cy) * z + H / 2], 1)
        c = col(self.s.get("color", "lime"))
        al = 1 - pout
        for i in range(0, len(pts) - 1, 2):
            if (i // 2) % 2 == 0:
                cv2.line(f, tuple(map(int, pts[i])), tuple(map(int, pts[i + 1])), c, 4, cv2.LINE_AA)
        if p < 0.999 and al > 0:
            hx, hy = pts[-1]
            cv2.circle(f, (int(hx), int(hy)), 16, c, 3, cv2.LINE_AA)
            cv2.circle(f, (int(hx), int(hy)), 8, (255, 255, 255), -1, cv2.LINE_AA)


# ------------------------------------------------------------------ thẻ báo chí
def news_layers(source, date, headline, w=900, note=""):
    ss = 2
    pad = 44
    f_src = font("xb", 30 * ss)
    f_head = font("xb", 50 * ss)
    f_note = font("semi_i", 24 * ss)
    tmp = ImageDraw.Draw(Image.new("L", (8, 8)))
    words = []
    for chunk, c in parse_markup(headline.replace("[h]", "[y]").replace("[/h]", "[/y]"), "black"):
        for wd in chunk.split():
            words.append((wd, c == "yellow"))
    maxw = (w - pad * 2) * ss
    lines, cur, cw = [], [], 0
    sp = tmp.textlength(" ", font=f_head)
    for wd, hl in words:
        ww = tmp.textlength(wd, font=f_head)
        if cur and cw + ww > maxw:
            lines.append(cur)
            cur, cw = [], 0
        cur.append((wd, hl, ww))
        cw += ww + sp
    lines.append(cur)
    lh = int(50 * ss * 1.3)
    top = pad * ss + 30 * ss + 34 * ss
    h = top + lh * len(lines) + (40 * ss if note else 0) + pad * ss
    card = Image.new("RGBA", (w * ss + 60 * ss, h + 60 * ss), (0, 0, 0, 0))
    ox, oy = 30 * ss, 24 * ss
    sh = rounded(w * ss, h, 14 * ss, fill=(0, 0, 0, 170), ss=1).filter(ImageFilter.GaussianBlur(14 * ss))
    card.alpha_composite(sh, (ox, oy + 14 * ss))
    card.alpha_composite(rounded(w * ss, h, 14 * ss, fill=(246, 244, 238, 255), ss=1), (ox, oy))
    d = ImageDraw.Draw(card)
    d.rectangle((ox, oy, ox + 12 * ss, oy + h), fill=C["lime"] + (255,))
    d.text((ox + pad * ss, oy + pad * ss - 6 * ss), source.upper(), font=f_src, fill=(20, 20, 20, 255))
    sw = tmp.textlength(source.upper(), font=f_src)
    d.text((ox + pad * ss + sw + 18 * ss, oy + pad * ss - 6 * ss), "•  " + date, font=f_src, fill=(120, 120, 120, 255))
    d.line((ox + pad * ss, oy + pad * ss + 44 * ss, ox + w * ss - pad * ss, oy + pad * ss + 44 * ss),
           fill=(200, 200, 200, 255), width=2 * ss)
    text = Image.new("RGBA", card.size, (0, 0, 0, 0))
    dt = ImageDraw.Draw(text)
    boxes = []
    y = oy + top
    for ln in lines:
        x = ox + pad * ss
        run = None
        for wd, hl, ww in ln:
            dt.text((x, y), wd, font=f_head, fill=(15, 15, 15, 255))
            if hl:
                if run and run[2] >= x - sp - 2:
                    run[2] = x + ww
                else:
                    run = [x - 6 * ss, y + 8 * ss, x + ww + 6 * ss, y + lh - 4 * ss]
                    boxes.append(run)
                run[2] = x + ww + 6 * ss
            else:
                run = None
            x += ww + sp
        y += lh
    if note:
        dt.text((ox + pad * ss, y + 6 * ss), note, font=f_note, fill=(120, 120, 120, 255))
    size = (card.width // ss, card.height // ss)
    return (pil_to_np(card.resize(size, Image.LANCZOS)), pil_to_np(text.resize(size, Image.LANCZOS)),
            [[v / ss for v in b] for b in boxes])


def shot_layers(path, hl, w=920, source="", date=""):
    """Ảnh chụp bài báo thật -> (thẻ RGBA, ảnh gốc đã thu nhỏ, các ô cần tô)."""
    img = Image.open(path).convert("RGB")
    s = w / img.width
    img = img.resize((w, int(img.height * s)), Image.LANCZOS)
    if img.height > 1000:
        img = img.crop((0, 0, w, 1000))
    bar_h = 64
    border = 10
    cw, ch = w + border * 2, img.height + bar_h + border * 2
    card = Image.new("RGBA", (cw + 80, ch + 90), (0, 0, 0, 0))
    ox, oy = 40, 30
    sh = rounded(cw, ch, 16, fill=(0, 0, 0, 190)).filter(ImageFilter.GaussianBlur(18))
    card.alpha_composite(sh, (ox, oy + 18))
    card.alpha_composite(rounded(cw, ch, 16, fill=(255, 255, 255, 255)), (ox, oy))
    d = ImageDraw.Draw(card)
    d.rectangle((ox + border, oy + border, ox + cw - border, oy + border + bar_h - 8), fill=(17, 17, 18, 255))
    fs = font("xb", 30)
    txt = (source or "").upper()
    d.text((ox + border + 22, oy + border + 14), txt, font=fs, fill=C["lime"] + (255,))
    if date:
        tw = d.textlength(txt + "  ", font=fs)
        d.text((ox + border + 22 + tw, oy + border + 14), "•  " + date, font=fs, fill=(170, 170, 170, 255))
    py = oy + border + bar_h
    card.paste(img, (ox + border, py))
    boxes = []
    for x, y, bw, bh in hl or []:
        x0, y0 = ox + border + x * s, py + y * s
        if y0 > py + img.height:
            continue
        boxes.append([x0 - 4, y0 + bh * s * 0.12, x0 + bw * s + 4, y0 + bh * s * 0.96])
    return pil_to_np(card), boxes


class News(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.shot = None
        if spec.get("shot") and Path(spec["shot"]).exists():
            try:
                self.shot, self.boxes = shot_layers(spec["shot"], spec.get("shot_hl"), min(820, ival(spec.get("w"), 820)),
                                                    spec.get("source", ""), spec.get("date", ""))
                self.rot = float(spec.get("rot", 0)) * 0.6
                self.done = None
                return
            except Exception as e:
                print("  ! ảnh báo lỗi:", e)
        self.card, self.text, self.boxes = news_layers(spec.get("source", ""), spec.get("date", ""), spec["headline"],
                                                      ival(spec.get("w"), 900), spec.get("note", ""))
        self.rot = float(spec.get("rot", 0))
        self.done = None

    def sfx(self):
        return [(self.t0, "paper"), (self.t0 + 0.45 * self.beat_dur(), "marker")] if self.shot is not None else [(self.t0, "paper")]

    def beat_dur(self):
        return 1.0

    def compose(self, p):
        if p >= 1 and self.done is not None:
            return self.done
        if self.shot is not None:            # bút dạ quang kiểu multiply lên ảnh báo thật
            a = self.shot.copy()
            tot = sum(max(1, b[2] - b[0]) for b in self.boxes) or 1
            left = tot * p
            for x0, y0, x1, y1 in self.boxes:
                L = min(left, x1 - x0)
                left -= L
                if L <= 1:
                    break
                ya, yb = max(0, int(y0)), min(a.shape[0], int(y1))
                xa, xb = max(0, int(x0)), min(a.shape[1], int(x0 + L))
                if yb - ya < 2 or xb - xa < 2:
                    continue
                roi = a[ya:yb, xa:xb, :3]
                hl = np.empty_like(roi)
                hl[:] = (190, 255, 60)
                a[ya:yb, xa:xb, :3] = cv2.multiply(roi, hl, scale=1 / 255)
            if self.rot:
                h, w = a.shape[:2]
                M = cv2.getRotationMatrix2D((w / 2, h / 2), self.rot, 1)
                a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
            if p >= 1:
                self.done = a
            return a
        a = self.card.copy()
        for x0, y0, x1, y1 in self.boxes:
            xe = x0 + (x1 - x0) * p
            if xe > x0 + 1:
                cv2.rectangle(a, (int(x0), int(y0)), (int(xe), int(y1)), C["lime"] + (255,), -1)
        al = self.text[..., 3:4].astype(np.float32) / 255
        a[..., :3] = (a[..., :3] * (1 - al) + self.text[..., :3] * al).astype(np.uint8)
        a[..., 3] = np.maximum(a[..., 3], self.text[..., 3])
        if self.rot:
            h, w = a.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), self.rot, 1)
            a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        if p >= 1:
            self.done = a
        return a

    def draw(self, f, t, cam):
        try:
            return self._draw(f, t, cam)
        except Exception as e:                # ảnh báo lỗi -> dùng thẻ báo vẽ tay, không để khung trống
            if self.shot is None:
                raise
            print("  ! ảnh chụp báo lỗi khi vẽ, chuyển sang thẻ vẽ tay:", e)
            self.shot, self.done = None, None
            self.card, self.text, self.boxes = news_layers(self.s.get("source", ""), self.s.get("date", ""),
                                                          self.s.get("headline") or "", 900, self.s.get("note", ""))
            self.rot = float(self.s.get("rot", 0))
            return self._draw(f, t, cam)

    def _draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_back(pin / 0.5, 1.2)
        hp = e_io((pin - 0.45) / 0.55)
        a = self.compose(hp)
        blit(f, a, sx, sy + 160 * (1 - k), z * self.scale * (0.9 + 0.1 * k), clamp(pin / 0.15) * (1 - pout))


# ------------------------------------------------------------------ nhân vật
def avatar_sprite(path, size, flag=None, ring="lime"):
    ss = 2
    s = size * ss
    img = Image.new("RGBA", (s + 40 * ss, s + 40 * ss), (0, 0, 0, 0))
    ox = oy = 20 * ss
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, s - 1, s - 1), fill=255)
    if path and Path(path).exists():
        ph = Image.open(path).convert("RGB")
        side = min(ph.width, ph.height)
        l = (ph.width - side) // 2
        t = int((ph.height - side) * 0.2)
        face = ph.crop((l, t, l + side, t + side)).resize((s, s), Image.LANCZOS)
    else:  # hình bóng người khi không có ảnh được phép dùng
        face = Image.new("RGB", (s, s), (48, 52, 58))
        d = ImageDraw.Draw(face)
        for i in range(s):
            v = int(70 - 30 * i / s)
            d.line((0, i, s, i), fill=(v, v + 4, v + 10))
        d.ellipse((s * .33, s * .18, s * .67, s * .52), fill=(150, 156, 165))
        d.ellipse((s * .14, s * .58, s * .86, s * 1.25), fill=(150, 156, 165))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse((ox, oy + 14 * ss, ox + s, oy + s + 14 * ss), fill=(0, 0, 0, 170))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(12 * ss)))
    img.paste(face, (ox, oy), mask)
    ImageDraw.Draw(img).ellipse((ox, oy, ox + s - 1, oy + s - 1), outline=col(ring) + (255,), width=7 * ss)
    out = img.resize((img.width // ss, img.height // ss), Image.LANCZOS)
    if flag:
        fl = Image.fromarray(flag_sprite(flag, int(size * 0.3)).a)
        out.alpha_composite(fl, (int(20 + size * 0.68), int(20 + size * 0.7)))
    return Sprite(pil_to_np(out))


class Profile(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        size = ival(spec.get("size"), 360)
        self.av = avatar_sprite(beat.images.get(spec.get("img")), size, spec.get("flag"), spec.get("ring", "lime"))
        self.name = text_sprite(spec.get("name", ""), size=spec.get("name_size", 50), kind="black",
                                color=spec.get("name_color", "lime"), max_w=size + 200)
        self.role = text_sprite(spec.get("role", ""), size=spec.get("role_size", 32), kind="semi_i", max_w=size + 220) \
            if spec.get("role") else None

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        sx, sy, z = self.screen(cam)
        k = e_back(pin / 0.45, 1.6)
        al = clamp(pin / 0.12) * (1 - pout)
        blit(f, self.av.a, sx, sy, z * self.scale * (0.5 + 0.5 * k), al, spr=self.av)
        y = sy + self.av.a.shape[0] * 0.5 * z - 6
        k2 = e_out((pin - 0.2) / 0.4)
        blit(f, self.name.a, sx, y + self.name.a.shape[0] * 0.5 + 18 * (1 - k2), z, al * k2, spr=self.name)
        if self.role:
            k3 = e_out((pin - 0.35) / 0.4)
            blit(f, self.role.a, sx, y + self.name.a.shape[0] * 0.95 + self.role.a.shape[0] * 0.4, z, al * k3, spr=self.role)


ELEMENTS.update({"pin": Pin, "maplabel": MapLabel, "route": Route, "news": News, "profile": Profile, "cluster": Cluster})


# ------------------------------------------------------------------ bố cục dựng sẵn (cho AI viết kịch bản)
def _auto(i, n, lo=0.12, hi=0.8):
    return lo + (hi - lo) * (i / max(1, n - 1) if n > 1 else 0.3)


def _cue(d, i, n, lo=0.12, hi=0.8):
    """at = từ khoá AI chọn; nếu không có / không khớp thì rải đều theo thời lượng câu thoại"""
    if i == 0:                                   # phần tử đầu tiên luôn hiện ngay, tránh khung trống
        return {"at": {"auto": min(lo, 0.15)}, "_auto": min(lo, 0.15)}
    return {"at": d.get("cue") or {"auto": _auto(i, n, lo, hi)}, "_auto": _auto(i, n, lo, hi)}


def _bg(spec, default=None):
    if spec.get("bg"):
        return spec["bg"]
    if spec.get("bg_video"):
        return {"type": "video", "img": spec["bg_video"], "dim": spec.get("dim", 0.5)}
    if spec.get("bg_img"):
        return {"type": "image", "img": spec["bg_img"], "dim": spec.get("dim", 0.36)}
    return default or {"type": "grid"}


def expand(spec):
    try:
        return _expand(spec)
    except Exception as e:  # AI viết sai cấu trúc -> lùi về tiêu đề đơn giản, không làm hỏng cả video
        print(f"  ! beat kind={spec.get('kind')} lỗi ({e}); dùng headline")
        words = re.sub(r"\[/?\w+\]", "", str(spec.get("title") or spec.get("narration", ""))).split()
        return _expand({"kind": "headline", "narration": spec.get("narration", ""), "enter": spec.get("enter", "whip"),
                        "title": " ".join(words[:8]).upper()})


def _pflags(lst):
    """Cờ chỉ có ý nghĩa khi so sánh/đối đầu >= 2 quốc gia khác nhau; cờ đơn lẻ (trang trí) thì bỏ."""
    lst = [str(x).lower() for x in (lst or []) if x]
    return lst if len(set(lst)) >= 2 else []


def _clean_flags(spec):
    spec = dict(spec)
    spec["flags"] = _pflags(spec.get("flags"))
    if isinstance(spec.get("center"), dict):
        spec["center"] = {**spec["center"], "flags": _pflags(spec["center"].get("flags"))}
    if isinstance(spec.get("people"), list):
        fl = [p.get("flag") for p in spec["people"] if isinstance(p, dict)]
        if len(set(f for f in fl if f)) < 2:
            spec["people"] = [{k: v for k, v in p.items() if k != "flag"} if isinstance(p, dict) else p
                              for p in spec["people"]]
    return spec


def _expand(spec):
    kind = spec.get("kind")
    spec = _clean_flags(spec)
    if kind == "board":
        return {**spec, "bg": {"type": "grid"}, "elements": []}
    if not kind or spec.get("elements"):
        return spec
    s = {k: v for k, v in spec.items()}
    E = []
    title = spec.get("title")

    def T(text, y, size=84, **kw):
        e = {"type": "title", "text": text, "y": y, "size": size, "at": kw.pop("at", 0.0)}
        e.update(kw)
        E.append(e)

    if kind == "map" and (spec.get("hook") or spec.get("place")):
        expand_maphook(spec, s, E, T, title, _cue)

    elif kind == "map":
        HN, SG = {"name": "Hà Nội", "lon": 105.85, "lat": 21.03}, {"name": "TP.HCM", "lon": 106.70, "lat": 10.78}

        def _pt(v, dflt):
            if isinstance(v, dict) and num(v.get("lon")) is not None and num(v.get("lat")) is not None:
                return dict(v, lon=num(v["lon"]), lat=num(v["lat"]))
            if isinstance(v, (list, tuple)) and len(v) >= 2 and num(v[0]) is not None:
                return {"name": "", "lon": num(v[0]), "lat": num(v[1])}
            return dict(dflt)
        pts = spec.get("points") if isinstance(spec.get("points"), list) else []
        spec["from"] = _pt(spec.get("from") or (pts[0] if pts else None), HN)
        spec["to"] = _pt(spec.get("to") or (pts[1] if len(pts) > 1 else None), SG)
        if not spec.get("highlight"):
            spec["highlight"] = ["VNM"]
        fr, to = spec["from"], spec["to"]
        fx, tx = lon360(fr["lon"]), lon360(to["lon"])
        in_vn = lambda p_: 101.5 <= lon360(p_["lon"]) <= 110.5 and 8.0 <= p_["lat"] <= 24.0
        domestic = (in_vn(fr) and in_vn(to)) or list(spec.get("highlight") or []) == ["VNM"]
        if domestic:                               # tin trong nước: luôn gói trọn dải đất Việt Nam
            spec = {**spec, "highlight": ["VNM"]}
            spec.setdefault("z_from", 6)
            spec.setdefault("z_mid", 13)
            spec.setdefault("z_to", 50)
            focus = spec.get("focus") or {"lon": 107.6, "lat": 15.2}
        else:
            focus = spec.get("focus") or {"lon": to["lon"] + 2.2, "lat": to["lat"] - 4.5}
        if spec.get("flat", THEME.get("flat_map", False)):      # bản đồ phẳng: giữ cả nước trong khung, không lao sát
            spec = {**spec, "z_to": min(float(num(spec.get("z_to")) or 13), 13.0)}
            if domestic:
                focus = {"lon": 106.3, "lat": 16.0}
        mid = {"lon": (fx + tx) / 2, "lat": max(fr["lat"], to["lat"]) + 4}
        r_at = spec.get("route_cue") or {"auto": 0.3}
        has_cl = bool(spec.get("clusters"))
        t_at = to.get("cue") or {"auto": 0.55}
        flat = bool(spec.get("flat", THEME.get("flat_map", False)))
        s["bg"] = {"type": "map", "highlight": spec.get("highlight", ["USA", "VNM"]), "flat": flat,
                   "rot": spec.get("rot", [-9.0, -3.0]) if not flat else [0.0, 0.0],
                   "flag_fill": spec.get("flag_fill", not flat),
                   "outline_at": {"auto": 0.03}, "camera": [
            {"at": 0, "lon": fr["lon"], "lat": fr["lat"], "z": spec.get("z_from", 9 if fx != tx else 6)},
            {"at": r_at, "_auto": 0.3, "lon": mid["lon"], "lat": mid["lat"], "z": spec.get("z_mid", 5.0), "move": 0.95},
            {"at": t_at, "_auto": 0.55, "lon": focus["lon"], "lat": focus["lat"], "z": spec.get("z_to", 62), "move": 0.8}]}
        dv = spec.get("_dive") if not flat else None
        if dv:                                     # bổ nhào xuống phố bằng ảnh vệ tinh nét cao
            s["bg"]["camera"] += [
                {"at": {"auto": 0.74}, "_auto": 0.74, "lon": dv["lon"], "lat": dv["lat"], "z": 1300, "move": 0.95},
                {"at": {"auto": 0.9}, "_auto": 0.9, "lon": dv["lon"], "lat": dv["lat"], "z": 5200, "move": 0.85}]
            if dv.get("name") and dv["name"].strip().lower() not in (str(to.get("name", "")).strip().lower(),
                                                                       str(fr.get("name", "")).strip().lower()):
                E.append({"type": "maplabel", "text": dv["name"], "lon": dv["lon"], "lat": dv["lat"], "size": 46,
                          "color": "lime", "dot": True, "min_z": 900, "at": {"auto": 0.8}, "_auto": 0.8})
        for ci, cl in enumerate((spec.get("clusters") or [])[:4]):
            if isinstance(cl, dict) and num(cl.get("lon")) is not None and num(cl.get("lat")) is not None:
                E.append({"type": "cluster", "lon": num(cl["lon"]), "lat": num(cl["lat"]), "n": int(num(cl.get("n")) or 16),
                          "spread": num(cl.get("spread")) or 0.5, "label": cl.get("label", ""),
                          "color": cl.get("color", "red"), **_cue(cl, ci, 4, 0.6, 0.85)})
        if not has_cl:
            E.append({"type": "pin", "lon": fr["lon"], "lat": fr["lat"], "label": fr.get("name", ""), "at": 0.25})
            E.append({"type": "route", "a": [fr["lon"], fr["lat"]], "b": [to["lon"], to["lat"]], "at": r_at,
                      "_auto": 0.3, "dur": 2.2})
            E.append({"type": "pin", "lon": to["lon"], "lat": to["lat"], "label": to.get("name", ""), "at": t_at,
                      "_auto": 0.55, "dt": 0.9})
        if "VNM" in spec.get("highlight", ["USA", "VNM"]):
            if not has_cl:
                E.append({"type": "maplabel", "text": "VIỆT NAM", "lon": 107.4, "lat": 13.0, "size": 50,
                          "color": "lime", "at": t_at, "_auto": 0.55, "dt": 1.2})
            for nm, lo, la in (("QĐ. Hoàng Sa", 111.6, 16.5), ("QĐ. Trường Sa", 114.0, 9.8)):
                E.append({"type": "maplabel", "text": nm, "lon": lo, "lat": la, "size": 26, "font": "xbi",
                          "color": "white", "dot": True, "min_z": 25, "at": t_at, "_auto": 0.55, "dt": 1.4})
        if title:
            T(title, 330, spec.get("size", 78), out="end")
        if spec.get("sub"):
            E.append({"type": "title", "text": spec["sub"], "y": 1560, "size": 56, "anim": "rise",
                      **_cue({"cue": spec.get("sub_cue")}, 1, 2, 0.5, 0.75)})

    elif kind == "headline":
        s["bg"] = _bg(spec)
        if spec.get("tag"):
            E.append({"type": "tag", "top": "THỰC HIỆN BỞI", "text": spec["tag"], "y": 560, "at": 0.1})
        T(title, spec.get("y", 820), spec.get("size", 90), out="end", cps=spec.get("cps", 45))
        if spec.get("sub"):
            E.append({"type": "title", "text": spec["sub"], "y": spec.get("y", 820) + 260, "size": 60,
                      "anim": "rise", **_cue({"cue": spec.get("sub_cue")}, 1, 2)})
        if spec.get("stamp"):
            st = spec["stamp"]
            E.append({"type": "stamp", "text": st["text"], "color": st.get("color", "red"), "x": 770, "y": 520,
                      "rot": 8, **_cue(st, 0, 2, 0.2, 0.5)})
        if len(spec.get("flags") or []) == 1:
            E.append({"type": "flag", "kind": spec["flags"][0], "x": 540, "y": 1340, "w": 220, "at": 0.3})
        elif spec.get("flags"):
            a, b = spec["flags"][:2]
            E.append({"type": "flag", "kind": a, "x": 300, "y": 1340, "w": 220, "at": 0.3})
            E.append({"type": "flag", "kind": b, "x": 780, "y": 1340, "w": 220, "at": 0.45})
            E.append({"type": "arrow", "pts": [[430, 1340], [650, 1340]], "color": "lime", "dash": True,
                      **_cue({"cue": spec.get("arrow_cue")}, 1, 2, 0.4, 0.7)})

    elif kind == "globe":
        def _gp(v, d):
            if isinstance(v, dict) and num(v.get("lon")) is not None and num(v.get("lat")) is not None:
                return dict(v, lon=num(v["lon"]), lat=num(v["lat"]))
            return dict(d)
        fr = _gp(spec.get("from"), {"name": "", "lon": -77.0, "lat": 38.9})
        to = _gp(spec.get("to"), {"name": "Việt Nam", "lon": 105.85, "lat": 21.03})
        s["bg"] = {"type": "globe", "from": fr, "to": to, "highlight": spec.get("highlight") or [],
                   "color": spec.get("color", "red")}
        s["min_dur"] = 3.2
        if title:
            T(title, 300, spec.get("size", 74), out="end")
        if spec.get("sub"):
            E.append({"type": "title", "text": spec["sub"], "y": 1640, "size": 56, "anim": "rise",
                      **_cue({"cue": spec.get("sub_cue")}, 1, 2, 0.5, 0.75)})

    elif kind == "split":
        s["bg"] = {"type": "grid"}
        E.append({"type": "split", "left": spec.get("left") or {}, "right": spec.get("right") or {}, "at": 0.05})

    elif kind == "dossier":
        s["bg"] = _bg(spec)
        E.append({"type": "dossier", "heading": spec.get("heading") or re.sub(r"\[/?\w+\]", "", title or ""),
                  "head": spec.get("head", "HỒ SƠ " + str(spec.get("tag", "01"))), "items": spec.get("items") or [],
                  "x": 540, "y": 900, "at": 0.05, "rot": -2.5})
        if spec.get("stamp"):
            st = spec["stamp"]
            E.append({"type": "stamp", "text": st.get("text", "MẬT"), "color": st.get("color", "red"), "x": 740,
                      "y": 1380, "rot": -12, "size": 96, **_cue(st, 1, 2, 0.6, 0.85)})

    elif kind == "news":
        s["bg"] = _bg(spec)
        cards = [c for c in spec.get("cards", []) if isinstance(c, dict)][:3]
        shots = [c for c in cards if c.get("shot")]
        if shots:                                   # có ảnh chụp báo thật -> chỉ đặt 1 tấm lớn
            cards = shots[:1]
        n = len(cards)
        if title:
            T(title, 360, spec.get("size", 64), out="end")
        y0 = 980 if n == 1 else (780 if n == 2 else 680)
        step = 400 if n == 2 else 330
        for i, c in enumerate(cards):
            E.append({"type": "news", "source": c.get("source", ""), "date": c.get("date", ""),
                      "shot": c.get("shot"), "shot_hl": c.get("shot_hl"),
                      "headline": c.get("headline", ""), "note": c.get("note", ""), "x": 540 + (25 if i % 2 else -20),
                      "y": (1110 if c.get("shot") else y0 + i * step), "rot": (-2.2 if i % 2 == 0 else 1.8),
                      **({"at": {"auto": 0.02}, "_auto": 0.02} if n == 1 and not c.get("cue") else _cue(c, i, n, 0.05, 0.6))})

    elif kind == "flow":
        s["bg"] = _bg(spec)
        ce = spec["center"]
        ch = spec.get("children", [])[:3]
        n = len(ch)
        xs = [290, 790] if n == 2 else ([540] if n == 1 else [190, 540, 890])
        bw = 420 if n <= 2 else 300
        first = ch[0].get("cue") if ch else None
        s["camera"] = [{"at": 0, "x": 540, "y": 760, "z": 1.22},
                       {"at": first or {"auto": 0.35}, "_auto": 0.35, "x": 540, "y": 960, "z": 1.0, "move": 0.7}]
        E.append({"type": "box", "caption": ce.get("caption", ""), "label": ce["label"], "x": 540, "y": 760, "w": 600,
                  "size": ce.get("size", 62), "flags": ce.get("flags", []), "color": ce.get("color", "lime"), "at": 0.15})
        for i, c in enumerate(ch):
            cu = _cue(c, i, n, 0.35, 0.8)
            E.append({"type": "arrow", "pts": [[540, 900], [540, 990], [xs[i], 990], [xs[i], 1080]], **cu})
            E.append({"type": "box", "caption": c.get("caption", ""), "label": c["label"], "x": xs[i], "y": 1190,
                      "w": bw, "size": c.get("size", 96 if len(c["label"]) <= 4 else 58), "color": c.get("color", "lime"),
                      "label_color": c.get("label_color"), **cu, "dt": 0.25})
        if spec.get("note"):
            E.append({"type": "title", "text": spec["note"], "font": "semi_i", "y": 1450, "size": 34, "color": "gray",
                      "anim": "rise", **_cue({"cue": spec.get("note_cue")}, 1, 2, 0.5, 0.9)})
        if title:
            T(title, 470, spec.get("size", 60), out="end")

    elif kind == "number":
        s["bg"] = _bg(spec)
        if title:
            T(title, 520, spec.get("size", 66), out="end")
        if num(spec.get("value")) is None:
            raise ValueError("number thiếu số")
        _nlen = len(str(spec.get("prefix", "")) + str(spec.get("value")) + str(spec.get("suffix", "")))
        _nsize = int(min(230, max(110, 1500 / max(1, _nlen) * 1.25)))     # số dài thì thu nhỏ cho vừa 1 dòng
        E.append({"type": "number", "value": num(spec["value"]), "dec": spec.get("dec", 0), "prefix": spec.get("prefix", ""),
                  "suffix": spec.get("suffix", ""), "y": 880, "size": spec.get("value_size", _nsize),
                  "color": spec.get("color", "lime"), "label": spec.get("label"), "label_size": 54,
                  "at": {"auto": 0.05}})                     # con số chính hiện ngay đầu cảnh
        if spec.get("sub"):
            _sl = len(re.sub(r"\[/?\w+\]", "", str(spec["sub"])))
            E.append({"type": "title", "text": spec["sub"], "y": 1250, "size": 104 if _sl <= 12 else (78 if _sl <= 22 else 60),
                      "anim": "pop", **_cue({"cue": spec.get("sub_cue")}, 1, 2, 0.15, 0.6)})
        if spec.get("flags"):
            for i, fk in enumerate(spec["flags"][:2]):
                E.append({"type": "flag", "kind": fk, "x": 400 + 280 * i, "y": 1500, "w": 170, "at": 0.5 + 0.15 * i})

    elif kind == "bars":
        s["bg"] = _bg(spec)
        if title:
            T(title, 400, spec.get("size", 64), out="end")
        items = [dict(it, value=num(it.get("value"))) for it in spec["items"] if num(it.get("value")) is not None]
        if not items:
            raise ValueError("bars không có số hợp lệ")
        if len(items) == 1:                          # 1 cột trông trống trải -> dùng số lớn
            it = items[0]
            v = it["value"]
            return _expand(dict(spec, kind="number", value=v, suffix=spec.get("unit", "%"),
                                dec=0 if float(v).is_integer() else (2 if abs(v * 10 - round(v * 10)) > 1e-6 else 1),
                                label=it.get("label", ""), items=None))
        n = len(items)
        its = []
        for i, it in enumerate(items):
            d = dict(it)
            d["at"] = it.get("cue") or {"auto": _auto(i, n, 0.1, 0.75)}
            its.append(d)
        E.append({"type": "bars", "x": 540, "y": 1040, "w": 900, "h": 900, "unit": spec.get("unit", "%"),
                  "dec": spec.get("dec", 1), "max": num(spec.get("max")) or max(i["value"] for i in items), "at": 0.1,
                  "items": its})
        if spec.get("note"):
            E.append({"type": "title", "text": spec["note"], "font": "semi_i", "y": 1660, "size": 32, "color": "gray",
                      "anim": "rise", "at": 0.6})

    elif kind == "compare":
        s["bg"] = _bg(spec)
        L, R = spec["left"], spec["right"]
        if title:
            T(title, 470, spec.get("size", 66), out="end")
        lc, rc = {"at": 0.1}, {"at": {"auto": 0.3}, "_auto": 0.3}   # ô trái hiện ngay khi vào cảnh, tránh khung trống
        E.append({"type": "box", "caption": L.get("caption", ""), "label": L["label"], "x": 282, "y": 820, "w": 450,
                  "size": 124, "color": L.get("color", "lime"), **lc})
        E.append({"type": "title", "text": "VS", "y": 835, "size": 64, "color": "gray", "anim": "pop", **lc, "dt": 0.4})
        if L.get("note"):
            E.append({"type": "title", "text": L["note"], "font": "xbi", "color": L.get("color", "lime"), "x": 282,
                      "y": 1110, "size": 52, "max_w": 460, "anim": "rise", **lc, "dt": 0.6})
        E.append({"type": "box", "caption": R.get("caption", ""), "label": R["label"], "x": 798, "y": 820, "w": 450,
                  "size": 124, "color": R.get("color", "red"), **rc})
        if R.get("note"):
            E.append({"type": "title", "text": R["note"], "font": "xbi", "color": R.get("color", "red"), "x": 798,
                      "y": 1110, "size": 52, "max_w": 460, "anim": "rise", **rc, "dt": 0.6})
        if spec.get("people"):
            pp = spec["people"]
            E.append({"type": "people", "n": pp.get("n", 10), "cols": 5, "x": 540, "y": 1280, "size": 92,
                      "spacing": 150, "at": pp.get("cue") or {"auto": 0.3}, "_auto": 0.3,
                      "alt_at": pp.get("alt_cue") or {"auto": 0.7}, "alt_n": pp.get("alt_n", 6)})

    elif kind == "profiles":
        s["bg"] = _bg(spec)
        ps = spec.get("people", [])[:2]
        n = len(ps)
        if title:
            T(title, 400, spec.get("size", 66), out="end")
        xs, size = ([540], 440) if n == 1 else ([270, 810], 310)
        for i, p in enumerate(ps):
            E.append({"type": "profile", "name": p["name"], "role": p.get("role", ""), "img": p.get("img"),
                      "flag": p.get("flag"), "x": xs[i], "y": 900, "size": size, **_cue(p, i, n, 0.05, 0.45)})
        if spec.get("between") and n == 2:
            E.append({"type": "title", "text": spec["between"], "y": 905, "size": 34, "color": "lime", "anim": "pop", "max_w": 200,
                      **_cue({"cue": spec.get("between_cue")}, 1, 2, 0.3, 0.55)})
        if spec.get("note"):
            E.append({"type": "title", "text": spec["note"], "y": 1420, "size": 56, "anim": "rise", "max_w": 960,
                      **_cue({"cue": spec.get("note_cue")}, 1, 2, 0.4, 0.75)})

    elif kind == "photos":
        s["bg"] = _bg(spec)
        if spec.get("tag"):
            T(f"[g]{spec['tag']}", 390, 150, anim="pop", at=0.05)
        if title:
            T(title, 620, spec.get("size", 80), out="end", at=0.1)
        ph = spec.get("photos", [])[:2]
        n = len(ph)
        lay = [(540, 1180, 820, 560, -2)] if n == 1 else [(330, 1040, 520, 380, -4), (760, 1500, 440, 300, 5)]
        for i, p in enumerate(ph):
            x, y, w, h, r = lay[i]
            E.append({"type": "photo", "img": p["img"], "caption": p.get("caption", ""), "x": x, "y": y, "w": w, "h": h,
                      "rot": r, **_cue(p, i, n, 0.2, 0.6)})
        if spec.get("stamp"):
            st = spec["stamp"]
            E.append({"type": "stamp", "text": st["text"], "color": st.get("color", "lime"), "x": 790, "y": 990,
                      "rot": 8, "size": 70, **_cue(st, 1, 2, 0.4, 0.8)})

    elif kind == "list":
        s["bg"] = _bg(spec)
        if spec.get("tag"):
            T(f"[g]{spec['tag']}", 390, 150, anim="pop", at=0.05)
        if title:
            T(title, 580, spec.get("size", 90), at=0.1, out="end")
        if num(spec.get("value")) is not None:
            E.append({"type": "number", "value": num(spec["value"]), "dec": spec.get("dec", 0), "suffix": spec.get("suffix", ""),
                      "prefix": spec.get("prefix", ""), "y": 880, "size": 250, "color": spec.get("color", "lime"),
                      "label": spec.get("label"), **_cue({"cue": spec.get("cue")}, 0, 2, 0.15, 0.4)})
        items = spec.get("items", [])[:3]
        n = len(items)
        xs = {1: [540], 2: [300, 780], 3: [190, 540, 890]}.get(n, [])
        for i, it in enumerate(items):
            E.append({"type": "box", "label": it["label"], "caption": it.get("caption", ""), "color": it.get("color", "white"),
                      "label_color": it.get("color", "white"), "x": xs[i], "y": 1400, "w": 300 if n == 3 else 420,
                      "size": 46, **_cue(it, i, n, 0.45, 0.8)})
        if spec.get("note"):
            E.append({"type": "title", "text": spec["note"], "font": "xbi", "y": 1600, "size": 46, "anim": "rise",
                      **_cue({"cue": spec.get("note_cue")}, 1, 2, 0.6, 0.85)})

    elif kind == "cta":
        s["bg"] = _bg(spec)
        T(title or "ĐIỀU CẦN THEO DÕI", 470, spec.get("size", 72), color="lime")
        if spec.get("box"):
            b = spec["box"]
            E.append({"type": "box", "caption": b.get("caption", ""), "label": b["label"], "label_color": "white",
                      "color": b.get("color", "red"), "x": 540, "y": 770, "w": 780, "size": 64, **_cue(b, 0, 2, 0.1, 0.4)})
        E.append({"type": "title", "text": f"THEO DÕI\n[g]{spec.get('channel', 'TÀI CHÍNH VIỆT').upper()}", "y": 1180,
                  "size": 100, "anim": "pop", **_cue({"cue": spec.get("channel_cue")}, 1, 2, 0.4, 0.6)})
        E.append({"type": "title", "text": spec.get("note", "Thông tin tham khảo, không phải khuyến nghị đầu tư"),
                  "font": "semi", "y": 1640, "size": 28, "color": "gray", "anim": "rise", "at": {"auto": 0.5}, "_auto": 0.5})
    elif kind in NQS_KINDS:
        expand_nqs(spec, s, E, T, title)
    else:
        raise ValueError(f"kind lạ: {kind}")
    s["elements"] = E
    return s


# ------------------------------------------------------------------ beat
def norm(s):
    s = s.lower()
    return re.sub(r"[^\w%,\.]+", " ", s).strip()


def _report(what, beat):
    import traceback
    print(f"  ! beat {beat.i + 1} ({beat.kind}) lỗi khi vẽ {what}: bỏ qua phần này")
    traceback.print_exc()


class Beat:
    def __init__(self, i, spec, words, speech, images, work, ai_keys=(), tr_out=0.0):
        self.kind = spec.get("kind")
        self.board = None
        self.bnodes = []
        spec = expand(spec)
        self.i, self.spec, self.words, self.images, self.work = i, spec, words, images, work
        self.ai_keys = set(ai_keys)
        self.speech = speech
        self.tr_out = tr_out
        self.dur = max(float(spec.get("min_dur", 0)), LEAD + speech + float(spec.get("tail", TAIL)))
        self.text = spec["narration"]
        self.enter = spec.get("enter", "whip") if i > 0 else spec.get("enter", "none")
        bgs = spec.get("bg", {"type": "grid"})
        self.images = images
        t_ = bgs.get("type")
        self.bg = MapBG(bgs, self) if t_ == "map" else (GlobeBG(bgs, self) if t_ == "globe" else Background(bgs, images))
        cams = spec.get("camera") or [{"at": 0, "x": W / 2, "y": H / 2, "z": 1}]
        self.cams = sorted([(self.when(c.get("at", 0), c.get("_auto")), float(c.get("x", W / 2)), float(c.get("y", H / 2)),
                             float(c.get("z", 1)), float(c.get("move", 0.6))) for c in cams])
        self.drift = float(spec.get("drift", 0.035))
        self.els = []
        for e in spec.get("elements", []):
            try:
                self.els.append(ELEMENTS[e["type"]](e, self))
            except Exception as ex:          # một phần tử lỗi (thiếu ảnh...) thì bỏ, không hỏng cả cảnh
                print(f"  bỏ phần tử {e.get('type')} ở beat {getattr(self, 'i', '?')}: {ex}")
        self.shakes = [el.t0 for el in self.els if isinstance(el, Stamp)]

    def when(self, at, auto=None):
        """Số giây | {'auto': phần trăm câu thoại} | từ khoá trong câu thoại ('0%', 'Mỹ#2')."""
        if isinstance(at, (int, float)):
            return float(at)
        if isinstance(at, dict):
            return LEAD + self.speech * min(float(at.get("auto", 0.3)), 0.92)
        if at in (None, "start"):
            return 0.0
        if at == "end":
            return self.dur - 0.05
        key, nth = (str(at).split("#") + ["1"])[:2]
        key = norm(key).split()
        ws = [norm(w[2]) for w in self.words]
        hits = 0
        for i in range(len(ws)):
            if key and all(i + j < len(ws) and ws[i + j].startswith(key[j]) for j in range(len(key))):
                hits += 1
                if hits == int(nth or 1):
                    return LEAD + min(self.words[i][0], self.speech * 0.55)   # không để khung trống quá lâu
        if auto is not None:
            return LEAD + self.speech * float(auto)
        print(f"  ! không thấy từ khoá '{at}' trong beat {self.i + 1}")
        return LEAD + 0.2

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
        """Vẽ 1 khung. Phần tử nào lỗi thì in lỗi 1 lần rồi bỏ qua, video vẫn dựng tiếp."""
        if self.board is not None:
            try:
                return self.board.frame(self.start + t, self)
            except Exception:
                _report("bảng sơ đồ", self)
                self.board = None
        cam = self.camera(t)
        try:
            f = self.bg.render(t, self.dur, cam)
        except Exception:
            _report("nền " + type(self.bg).__name__, self)
            self.bg = Background({"type": "grid"}, self.images)
            f = self.bg.render(t, self.dur, cam)
        for el in list(self.els):
            try:
                el.draw(f, t, cam)
            except Exception:
                _report(type(el).__name__, self)
                self.els.remove(el)
        return f

    def sfx(self):
        out = []
        for el in self.els:
            out += el.sfx()
        for n in self.bnodes:
            out.append((n["t"] - self.start, "pop"))
        return out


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
    if kind == "marker":
        n = int(0.55 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        band = noise - np.convolve(noise, np.ones(3) / 3, "same")
        am = 0.6 + 0.4 * np.sin(2 * np.pi * 9 * t) ** 2
        return 0.28 * band * am * np.minimum(1, t * 40) * np.exp(-np.maximum(0, t - 0.4) * 25)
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
    if kind == "paper":
        n = int(0.3 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        crackle = noise * (rng.random(n) > 0.7)
        return 0.22 * (noise - np.convolve(noise, np.ones(6) / 6, "same") + 0.6 * crackle) * np.exp(-t * 9)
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


# ------------------------------------------------------------------ chuyển cảnh (2 cảnh chồng lên nhau)
TR = {"whip": 0.5, "whip_up": 0.5, "zoom": 0.6, "flash": 0.45, "fade": 0.5, "none": 0.0, "board": 0.0}


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def tr_whip(A, B, k, vertical=False):
    e = e_io(k)
    if vertical:
        s = int(round(e * H))
        out = np.empty_like(A)
        out[:H - s] = A[s:]
        out[H - s:] = B[:s]
        b = int(2 + 220 * math.sin(math.pi * k) ** 2)
        return cv2.blur(out, (1, b)) if b > 2 else out
    s = int(round(e * W))
    out = np.empty_like(A)
    out[:, :W - s] = A[:, s:]
    out[:, W - s:] = B[:, :s]
    b = int(2 + 200 * math.sin(math.pi * k) ** 2)
    return cv2.blur(out, (b, 1)) if b > 2 else out


def _scale(f, s):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, s)
    return cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def tr_zoom(A, B, k):
    e = e_io(k)
    a = smooth((k - 0.35) / 0.3)
    out = cv2.addWeighted(_scale(A, 1 + 0.7 * e), 1 - a, _scale(B, 0.72 + 0.28 * e), a, 0)
    s = math.sin(math.pi * k) ** 2
    if s > 0.05:
        sm = cv2.resize(out, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3.5), (W, H))
        out = cv2.addWeighted(out, 1 - 0.85 * s, sm, 0.85 * s, 0)
    return out


def tr_flash(A, B, k):
    out = cv2.addWeighted(A, 1 - smooth((k - 0.4) / 0.2), B, smooth((k - 0.4) / 0.2), 0)
    w = math.sin(math.pi * k) ** 3
    return cv2.addWeighted(out, 1 - w, np.full_like(out, 255), w, 0)


def tr_fade(A, B, k):
    e = e_io(k)
    return cv2.addWeighted(A, 1 - e, B, e, 0)


def transition(kind, A, B, k):
    if kind == "whip":
        return tr_whip(A, B, k)
    if kind == "whip_up":
        return tr_whip(A, B, k, vertical=True)
    if kind == "zoom":
        return tr_zoom(A, B, k)
    if kind == "flash":
        return tr_flash(A, B, k)
    fn = {"push": tr_push, "wipe": tr_wipe, "burn": tr_burn, "iris": tr_iris, "glitch": tr_glitch,
          "slices": tr_slices, "spin": tr_spin}.get(kind)
    if kind == "push_up":
        return tr_push(A, B, k, vertical=True)
    if fn:
        return fn(A, B, k)
    return tr_fade(A, B, k)



# ================================================================== 5 MẪU EDIT
TFONT = HERE / "assets" / "tfonts"
THEMES = {
    1: dict(name="Tình Báo", accent=(196, 255, 58), bg=(22, 22, 22), grid=(40, 40, 40), pattern="grid",
            fonts=None, tr={}, anim={}, radius=18, box=(28, 28, 28, 235), overlay=None, captions=None,
            grade=None, bpm=100),
    2: dict(name="Bản Tin", accent=(255, 204, 0), bg=(9, 18, 38), grid=(24, 40, 74), pattern="diag",
            fonts={"black": "Anton.ttf", "xbi": "Anton.ttf", "semi_i": "RobotoC-SBI.ttf", "xb": "RobotoC-XB.ttf",
                   "semi": "RobotoC-SB.ttf"},
            tr={"whip": "push", "whip_up": "push_up", "zoom": "wipe", "fade": "wipe"}, anim={"type": "wipe"},
            radius=4, box=(12, 24, 50, 235), overlay="bantin", captions="box", grade="cool", bpm=104,
            red=(235, 38, 48)),
    3: dict(name="Hồ Sơ", accent=(255, 178, 62), bg=(27, 21, 16), grid=(52, 41, 30), pattern="paper",
            fonts={"black": "Bitter-Black.ttf", "xbi": "Bitter-XBI.ttf", "semi_i": "Crimson-SBI.ttf",
                   "xb": "Bitter-XB.ttf", "semi": "Bitter-SB.ttf"},
            tr={"whip": "burn", "whip_up": "iris", "flash": "burn"}, anim={}, radius=6, box=(38, 29, 21, 235),
            overlay="hoso", captions=None, grade="warm", bpm=84),
    4: dict(name="Dữ Liệu", accent=(0, 229, 255), bg=(5, 9, 17), grid=(24, 48, 70), pattern="dots",
            fonts={"black": "Fira-Black.ttf", "xbi": "Fira-XB.ttf", "semi_i": "Fira-MI.ttf", "xb": "Fira-XB.ttf",
                   "semi": "Fira-SB.ttf"},
            tr={"whip": "glitch", "whip_up": "slices", "zoom": "glitch", "flash": "glitch", "fade": "slices"},
            anim={}, radius=2, box=(8, 16, 28, 235), overlay="dulieu", captions="line", grade="teal", bpm=112),
    5: dict(name="Tạp Chí", accent=(255, 122, 48), bg=(14, 12, 16), grid=(34, 30, 38), pattern="glow",
            fonts={"black": "Gelasio-BI.ttf", "xbi": "Gelasio-BI.ttf", "semi_i": "Gelasio-MI.ttf",
                   "xb": "Source-Black.ttf", "semi": "Source-SB.ttf"},
            tr={"whip": "spin", "whip_up": "iris", "zoom": "push_up"}, anim={"type": "mask"},
            radius=28, box=(26, 22, 30, 235), overlay="tapchi", captions=None, grade="contrast", bpm=92),
    6: dict(name="Người Quan Sát", accent=(245, 166, 35), bg=(19, 19, 21), grid=(29, 29, 31), pattern="grid",
            fonts=None, tr={}, anim={}, radius=14, box=(30, 30, 32, 235), overlay=None, captions=None,
            grade="soft_warm", bpm=96, flat_map=True),
}
THEME_ID = int(os.getenv("MOTION_THEME", "1") or 1)
THEME = dict(THEMES[1], id=1)
_BASE_C = dict(C)
_PAT = {}


def num(v):
    """Đọc số an toàn từ kịch bản AI: 74, "74", "1,5", "12%", "" -> None khi không đọc được."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    t = re.sub(r"[^0-9,.\-]", "", str(v))
    if t.count(",") == 1 and "." not in t:
        t = t.replace(",", ".")
    t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


VN_ROUTE = ({"name": "Hà Nội", "lon": 105.85, "lat": 21.03}, {"name": "TP.HCM", "lon": 106.70, "lat": 10.78})


def trim_story(story, max_words=590):
    """Kịch bản quá dài (> ~2 phút): bỏ bớt các cảnh phụ ở giữa (headline/ảnh/so sánh/danh sách), giữ mở đầu, kết, bản đồ, báo, sơ đồ."""
    import copy
    beats = story.get("beats") or []
    wc = lambda b: len(str(b.get("narration", "")).split())
    total = sum(wc(b) for b in beats)
    if total <= max_words + 20:
        return story
    s = copy.deepcopy(story)
    bs = s["beats"]
    filler = ("headline", "photos", "compare", "list", "flow", "number", "bars")
    cand = [i for i in range(3, len(bs) - 2) if bs[i].get("kind") in filler]
    order = sorted(cand, key=lambda i: (["headline", "photos", "list", "compare", "flow", "bars", "number"].index(bs[i]["kind"]), -i))
    drop = set()
    for i in order:
        if total <= max_words:
            break
        if bs[i].get("chapter") and i + 1 < len(bs):
            bs[i + 1]["chapter"] = True
        drop.add(i)
        total -= wc(bs[i])
    s["beats"] = [b for i, b in enumerate(bs) if i not in drop]
    print(f"Rút gọn kịch bản: bỏ {len(drop)} cảnh phụ, còn {total} chữ (~2 phút)")
    return s


def ensure_map_intro(story):
    """Luôn có cảnh bản đồ vệ tinh ở đoạn mở đầu (3 cảnh đầu)."""
    import copy
    beats = story.get("beats") or []
    if any(b.get("kind") == "map" for b in beats[:3]):
        return story
    s = copy.deepcopy(story)
    for i in (0, 1):
        if i < len(s["beats"]) and s["beats"][i].get("kind") == "headline":
            b = s["beats"][i]
            b.update(kind="map", place={"name": "Hà Nội", "lon": 105.85, "lat": 21.03},
                     hook={"value": re.sub(r"\[/?\w+\]", "", str(b.get("title", ""))).split("\n")[0][:28],
                           "icon": "banknote"})
            for k in ("bg_img", "stamp", "flags", "tag", "y"):
                b.pop(k, None)
            print(f"Thêm bản đồ vệ tinh vào cảnh {i + 1}")
            break
    return s


def apply_theme(n):
    """Đặt mẫu edit 1..5 (màu, font, nền, chuyển cảnh, lớp phủ, nhạc)."""
    global THEME
    try:
        n = int(n or 1)
    except (TypeError, ValueError):
        n = 1
    n = n if n in THEMES else 1
    if THEME.get("id") == n and THEME.get("_on"):
        return THEME
    th = dict(THEMES[n], id=n, _on=True)
    C.update(_BASE_C)
    C["lime"], C["bg"], C["grid"], C["dark"] = th["accent"], th["bg"], th["grid"], th["box"][:3]
    if th.get("red"):
        C["red"] = th["red"]
    for k, f in (th["fonts"] or {}).items():
        if (TFONT / f).exists():
            FONT_FILES[k] = str(TFONT / f)
    _fonts.clear()
    _PAT.clear()
    THEME = th
    print(f"Mẫu edit {n}: {th['name']}")
    return th


def theme_anim(a):
    return THEME.get("anim", {}).get(a, a)


def theme_story(story):
    """Bản sao kịch bản với chuyển cảnh đổi theo mẫu."""
    import copy
    s = copy.deepcopy(story)
    trm = THEME.get("tr", {})
    for i, b in enumerate(s["beats"]):
        if i > 0:
            b["enter"] = trm.get(b.get("enter", "whip"), b.get("enter", "whip"))
    return s


def pattern_image():
    if "pat" in _PAT:
        return _PAT["pat"]
    bw, bh = int(W * 1.25), int(H * 1.25)
    kind, gr = THEME["pattern"], C["grid"]
    rng = np.random.default_rng(7)
    f = np.empty((bh, bw, 3), np.uint8)
    f[:] = C["bg"]
    if kind == "diag":
        g = np.linspace(1.5, 0.75, bh, dtype=np.float32)[:, None, None]
        f = np.clip(f.astype(np.float32) * g, 0, 255).astype(np.uint8)
        for x in range(-bh, bw, 44):
            cv2.line(f, (x, 0), (x + bh, bh), gr, 2, cv2.LINE_AA)
    elif kind == "dots":
        for y in range(0, bh, 40):
            for x in range(0, bw, 40):
                cv2.circle(f, (x, y), 2, gr, -1, cv2.LINE_AA)
        hi = tuple(min(255, int(c * 2.2)) for c in gr)
        for y in range(0, bh, 200):
            for x in range(0, bw, 200):
                cv2.line(f, (x - 10, y), (x + 10, y), hi, 2)
                cv2.line(f, (x, y - 10), (x, y + 10), hi, 2)
    elif kind == "paper":
        n = cv2.resize(rng.normal(0, 1, (bh // 6, bw // 6)).astype(np.float32), (bw, bh), interpolation=cv2.INTER_CUBIC)
        tex = n * 9 + rng.normal(0, 4, (bh, bw)).astype(np.float32)
        f = np.clip(f.astype(np.float32) + tex[..., None], 0, 255).astype(np.uint8)
        for y in range(0, bh, 72):
            cv2.line(f, (0, y), (bw, y), gr, 1, cv2.LINE_AA)
    elif kind == "glow":
        sw, sh = bw // 8, bh // 8
        sm = np.empty((sh, sw, 3), np.uint8)
        sm[:] = C["bg"]
        acc = tuple(int(a * 0.42 + b * 0.58) for a, b in zip(C["lime"], C["bg"]))
        cv2.circle(sm, (int(sw * .15), int(sh * .2)), int(sw * .38), acc, -1)
        cv2.circle(sm, (int(sw * .9), int(sh * .8)), int(sw * .42), (64, 38, 112), -1)
        sm = cv2.GaussianBlur(sm, (0, 0), sw * .16)
        f = cv2.resize(sm, (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        f = np.clip(f + rng.normal(0, 2.5, (bh, bw, 1)), 0, 255).astype(np.uint8)
    _PAT["pat"] = f
    return f


# ---------------------------------------------------------------- chuyển cảnh thêm
TR.update({"push": 0.5, "push_up": 0.5, "wipe": 0.6, "burn": 0.75, "iris": 0.6, "glitch": 0.4, "slices": 0.55,
           "spin": 0.6})


def _blurmix(out, s):
    if s <= 0.05:
        return out
    sm = cv2.resize(out, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3.5), (W, H))
    return cv2.addWeighted(out, 1 - 0.85 * s, sm, 0.85 * s, 0)


def tr_push(A, B, k, vertical=False):
    e = e_io(k)
    out = np.empty_like(A)
    if vertical:
        s = int(round(e * H))
        out[:H - s], out[H - s:] = A[s:], B[:s]
        if 0 < s < H:
            cv2.rectangle(out, (0, H - s - 10), (W, H - s + 4), C["red"], -1)
            cv2.rectangle(out, (0, H - s + 4), (W, H - s + 10), C["lime"], -1)
    else:
        s = int(round(e * W))
        out[:, :W - s], out[:, W - s:] = A[:, s:], B[:, :s]
        if 0 < s < W:
            cv2.rectangle(out, (W - s - 12, 0), (W - s + 4, H), C["red"], -1)
            cv2.rectangle(out, (W - s + 4, 0), (W - s + 11, H), C["lime"], -1)
    return out


def _ucoord():
    if "U" not in _PAT:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        _PAT["U"] = xx + (H - yy) * (320 / H)
    return _PAT["U"]


def tr_wipe(A, B, k):
    U = _ucoord()
    lead = (W + 320 + 520) * e_io(k)
    trail = lead - 520
    out = A.copy()
    out[U < lead] = C["red"]
    out[U < lead - 150] = C["lime"]
    m = U < trail
    out[m] = B[m]
    return out


def _leak():
    if "leak" not in _PAT:
        sw, sh = W // 8, H // 8
        sm = np.zeros((sh, sw, 3), np.uint8)
        cv2.circle(sm, (int(sw * .3), int(sh * .4)), int(sw * .45), (255, 150, 40), -1)
        cv2.circle(sm, (int(sw * .75), int(sh * .6)), int(sw * .35), (255, 220, 120), -1)
        sm = cv2.GaussianBlur(sm, (0, 0), sw * .18)
        _PAT["leak"] = cv2.resize(sm, (W + 600, H), interpolation=cv2.INTER_CUBIC)
    return _PAT["leak"]


def tr_burn(A, B, k):
    a = smooth((k - 0.3) / 0.4)
    out = cv2.addWeighted(A, 1 - a, B, a, 0)
    w = math.sin(math.pi * k) ** 2
    x0 = int(600 * k)
    L = _leak()[:, x0:x0 + W]
    return cv2.addWeighted(out, 1.0, L, 0.9 * w, 0)


def tr_iris(A, B, k):
    r = int(e_io(k) * math.hypot(W, H) / 2 * 1.02)
    out = _scale(A, 1 + 0.12 * k)
    if r > 1:
        mask = np.zeros((H, W), np.uint8)
        cv2.circle(mask, (W // 2, H // 2), r, 255, -1)
        cv2.copyTo(B, mask, out)
        cv2.circle(out, (W // 2, H // 2), r, C["lime"], 7, cv2.LINE_AA)
    return out


def tr_glitch(A, B, k):
    src = A if k < 0.5 else B
    w = math.sin(math.pi * k)
    rng = np.random.default_rng(int(k * 997))
    out = src.copy()
    d = int(34 * w)
    if d:
        out[:, :, 0] = np.roll(src[:, :, 0], d, axis=1)
        out[:, :, 2] = np.roll(src[:, :, 2], -d, axis=1)
    if 0.25 < k < 0.75:
        other = B if k < 0.5 else A
        for _ in range(3):
            y, h = int(rng.integers(0, H - 150)), int(rng.integers(20, 150))
            out[y:y + h] = other[y:y + h]
    for _ in range(int(12 * w) + 1):
        y, h = int(rng.integers(0, H - 130)), int(rng.integers(8, 130))
        out[y:y + h] = np.roll(out[y:y + h], int(rng.integers(-180, 180) * w), axis=1)
    if w > 0.6:
        out[::4] = (out[::4] * 0.6).astype(np.uint8)
    return out


def tr_slices(A, B, k, n=8):
    out = np.empty_like(A)
    hh = H // n
    for i in range(n):
        s = int(e_io(clamp(k * 1.6 - i * 0.6 / n)) * W)
        y0, y1 = i * hh, (H if i == n - 1 else (i + 1) * hh)
        if i % 2 == 0:
            out[y0:y1, :W - s], out[y0:y1, W - s:] = A[y0:y1, s:], B[y0:y1, :s]
        else:
            out[y0:y1, s:], out[y0:y1, :s] = A[y0:y1, :W - s], B[y0:y1, W - s:]
    return out


def tr_spin(A, B, k):
    e = e_io(k)
    a = smooth((k - 0.4) / 0.2)
    MA = cv2.getRotationMatrix2D((W / 2, H / 2), -16 * e, 1 + 0.55 * e)
    MB = cv2.getRotationMatrix2D((W / 2, H / 2), 16 * (1 - e), 0.72 + 0.28 * e)
    fa = cv2.warpAffine(A, MA, (W, H), borderMode=cv2.BORDER_REFLECT)
    fb = cv2.warpAffine(B, MB, (W, H), borderMode=cv2.BORDER_REFLECT)
    return _blurmix(cv2.addWeighted(fa, 1 - a, fb, a, 0), math.sin(math.pi * k) ** 2)


# ---------------------------------------------------------------- lớp phủ, phụ đề, chỉnh màu
def _lut():
    if "lut" not in _PAT:
        x = np.arange(256, dtype=np.float32) / 255
        g = THEME.get("grade")

        def con(v, a):
            return 0.5 + (v - 0.5) * a
        if g == "cool":
            r, gg, b = con(x, 1.06), con(x, 1.06), con(x, 1.06) + 0.025
        elif g == "warm":
            r, gg, b = x * 1.03 + 0.03, x * 0.99 + 0.012, x * 0.86 + 0.01
        elif g == "soft_warm":
            r, gg, b = con(x, 1.04) * 1.01 + 0.01, con(x, 1.04), con(x, 1.04) * 0.95 + 0.005
        elif g == "teal":
            r, gg, b = con(x, 1.08) * 0.9, con(x, 1.08) * 1.0, con(x, 1.08) + 0.04
        elif g == "contrast":
            r = gg = b = x - 0.55 * np.sin(2 * np.pi * x) / (2 * np.pi)
        else:
            r = gg = b = x
        lut = np.stack([r, gg, b], -1)
        _PAT["lut"] = (np.clip(lut, 0, 1) * 255).astype(np.uint8).reshape(1, 256, 3)
    return _PAT["lut"]


def _grain(fi):
    if "grain" not in _PAT:
        rng = np.random.default_rng(3)
        _PAT["grain"] = [np.repeat(rng.normal(128, 40, (H, W, 1)).clip(0, 255).astype(np.uint8), 3, 2)
                         for _ in range(3)]
    return _PAT["grain"][fi % 3]


def _scan():
    if "scan" not in _PAT:
        m = np.full((H, W, 3), 255, np.uint8)
        m[::4] = 222
        m[1::4] = 238
        _PAT["scan"] = m
    return _PAT["scan"]


def _txt(key, text, size, kind="xb", color="white", max_w=960, shadow=False, upper=False):
    k = ("txt", key, text, size, kind, color)
    if k not in _PAT:
        _PAT[k] = text_sprite(text, size=size, kind=kind, color=color, max_w=max_w, shadow=shadow, upper=upper)
    return _PAT[k]


def _panel(f, x0, y0, x1, y1, color, a=0.8):
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 > x0 and y1 > y0:
        roi = f[y0:y1, x0:x1]
        roi[:] = cv2.addWeighted(roi, 1 - a, np.full_like(roi, color), a, 0)


def caption_chunks(b):
    if hasattr(b, "_caps"):
        return b._caps
    ws = [w for w in b.words if w[2].strip()]
    groups, cur = [], []
    for w in ws:
        cur.append(w)
        if len(cur) >= 6 or (len(cur) >= 2 and re.search(r"[.,;:!?…]$", w[2])):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    caps = []
    for gi, g in enumerate(groups):
        t0 = LEAD + g[0][0]
        t1 = LEAD + (groups[gi + 1][0][0] if gi + 1 < len(groups) else b.speech + 0.25)
        caps.append((t0, t1, " ".join(w[2] for w in g).strip(" ,")))
    b._caps = caps
    return caps


def draw_captions(f, b, t, style):
    if b.spec.get("kind") == "cta":
        return
    for t0, t1, text in caption_chunks(b):
        if t0 <= t < t1:
            text = re.sub(r"[\[\]]", "", text)
            if style == "box":
                s = _txt("cap", text, 46, "xb", "white", 880)
                h, w = s.a.shape[:2]
                cy = 1765
                _panel(f, W / 2 - w / 2 - 22, cy - h / 2 + 4, W / 2 + w / 2 + 22, cy + h / 2 - 4, (10, 22, 48), 0.86)
                cv2.rectangle(f, (int(W / 2 - w / 2 - 22), int(cy - h / 2 + 4)),
                              (int(W / 2 - w / 2 - 12), int(cy + h / 2 - 4)), C["red"], -1)
                blit(f, s.a, W / 2, cy, 1.0)
            else:
                s = _txt("cap", text, 44, "semi", "white", 900)
                h, w = s.a.shape[:2]
                cy = 1765
                _panel(f, W / 2 - w / 2 - 14, cy - h / 2 + 8, W / 2 + w / 2 + 14, cy + h / 2 - 8, (0, 0, 0), 0.55)
                cv2.rectangle(f, (int(W / 2 - w / 2 - 14), int(cy + h / 2 - 8)),
                              (int(W / 2 + w / 2 + 14), int(cy + h / 2 - 4)), C["lime"], -1)
                blit(f, s.a, W / 2, cy, 1.0)
            return


OV = {"channel": "QUYỀN XÂY DÒNG TIỀN", "series": "", "date": ""}


def post(f, beats, i, T, total):
    th = THEME
    if th.get("grade"):
        f = cv2.LUT(f, _lut())
    ov = th.get("overlay")
    if not ov:
        return cv2.addWeighted(f, 1.0, _grain(int(T * FPS) // 2), 0.04, -0.04 * 128)
    b = beats[i]
    n = len(beats)
    prog = clamp(T / max(total, 1))
    fi = int(T * FPS)
    if ov == "bantin":
        ch = _txt("ch", OV["channel"].upper(), 34, "black", "white")
        sr = _txt("sr", (OV["series"] or "BẢN TIN").upper(), 30, "xb", "white")
        dt = _txt("dt", OV["date"], 28, "semi", "lime")
        y0, h = 150, 62
        x = 60
        cv2.rectangle(f, (x, y0), (x + ch.a.shape[1] + 20, y0 + h), C["red"], -1)
        blit(f, ch.a, x + 10, y0 + h / 2, 1.0, anchor=(0, 0.5))
        x2 = x + ch.a.shape[1] + 20
        _panel(f, x2, y0, x2 + sr.a.shape[1] + dt.a.shape[1] + 30, y0 + h, (10, 22, 48), 0.9)
        blit(f, sr.a, x2 + 8, y0 + h / 2, 1.0, anchor=(0, 0.5))
        blit(f, dt.a, x2 + sr.a.shape[1] + 18, y0 + h / 2, 1.0, anchor=(0, 0.5))
        cv2.rectangle(f, (60, y0 + h + 10), (W - 60, y0 + h + 15), (40, 52, 80), -1)
        cv2.rectangle(f, (60, y0 + h + 10), (60 + int((W - 120) * prog), y0 + h + 15), C["lime"], -1)
    elif ov == "hoso":
        f = cv2.addWeighted(f, 1.0, _grain(fi), 0.09, -0.09 * 128)
        f[:110] = (f[:110] * 0.08).astype(np.uint8)
        f[H - 110:] = (f[H - 110:] * 0.08).astype(np.uint8)
        lab = _txt("hs", f"HỒ SƠ  ·  {OV['date']}", 30, "semi_i", "lime")
        blit(f, lab.a, W / 2, 62, 1.0)
        no = _txt("hsn", f"{OV['channel'].upper()}   —   {i + 1:02d} / {n:02d}", 24, "semi", "gray")
        blit(f, no.a, W / 2, H - 56, 1.0)
    elif ov == "dulieu":
        f = cv2.multiply(f, _scan(), scale=1 / 255)
        a, L, th_ = C["lime"], 64, 4
        for (x, y, dx, dy) in [(48, 140, 1, 1), (W - 48, 140, -1, 1), (48, H - 170, 1, -1), (W - 48, H - 170, -1, -1)]:
            cv2.line(f, (x, y), (x + dx * L, y), a, th_)
            cv2.line(f, (x, y), (x, y + dy * L), a, th_)
        if (fi // 15) % 2 == 0:
            cv2.circle(f, (86, 186), 9, C["red"], -1, cv2.LINE_AA)
        tc = _txt("tc", f"LIVE  {int(T) // 60:02d}:{int(T) % 60:02d}", 28, "semi", "white")
        blit(f, tc.a, 104, 186, 1.0, anchor=(0, 0.5))
        no = _txt("no", f"{i + 1:02d}/{n:02d}", 28, "semi", "lime")
        blit(f, no.a, W - 76, 186, 1.0, anchor=(1, 0.5))
    elif ov == "tapchi":
        big = _txt("ch5", f"{i + 1:02d}", 66, "black", "lime")
        tot = _txt("ch5t", f"/ {n:02d}", 30, "semi", "gray")
        blit(f, big.a, 64, 190, 1.0, anchor=(0, 0.5))
        blit(f, tot.a, 64 + big.a.shape[1] - 14, 200, 1.0, anchor=(0, 0.5))
        nm = _txt("nm5", OV["channel"].upper(), 24, "xb", "white")
        blit(f, nm.a, W - 64, 190, 1.0, anchor=(1, 0.5))
        cv2.line(f, (W - 64 - nm.a.shape[1] + 10, 214), (W - 74, 214), C["lime"], 2)
        cv2.rectangle(f, (0, H - 7), (int(W * prog), H), C["lime"], -1)
    cs = th.get("captions")
    if cs:
        local = T - b.start
        draw_captions(f, b, local, cs)
    return f


# ---------------------------------------------------------------- thumbnail
def make_thumbnail(story, images, out, ai_keys=()):
    """Ảnh bìa 1080x1920 theo mẫu edit đang dùng."""
    th = THEME
    real = {k: v for k, v in images.items() if not str(k).startswith(("_prop", "_vid")) and not str(k).endswith("__cut")}
    paths = [images.get(story.get("thumb_img"))] + [real[k] for k in real if k not in ai_keys] + list(real.values())
    bgp = next((p for p in paths if p and Path(p).exists()), None)
    if bgp:
        im = cv2.cvtColor(cv2.imread(str(bgp)), cv2.COLOR_BGR2RGB)
        s = max(W / im.shape[1], H / im.shape[0])
        im = cv2.resize(im, (math.ceil(im.shape[1] * s), math.ceil(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        y0, x0 = (im.shape[0] - H) // 3, (im.shape[1] - W) // 2
        f = np.ascontiguousarray(im[y0:y0 + H, x0:x0 + W])
    else:
        f = np.ascontiguousarray(pattern_image()[:H, :W]) if th["pattern"] != "grid" else np.full((H, W, 3), C["bg"], np.uint8)
    # nền tối dần xuống dưới để chữ nổi
    g = np.clip((np.arange(H, dtype=np.float32) - H * 0.28) / (H * 0.42), 0, 1)[:, None, None] * 0.9
    base = np.empty_like(f)
    base[:] = C["bg"]
    f = (f * (1 - g) * 0.92 + base * g).astype(np.uint8)
    f = cv2.multiply(f, vignette(), scale=1 / 255)
    if th.get("grade"):
        f = cv2.LUT(f, _lut())
    head = story.get("thumb_text") or (story["beats"][0].get("title") if story.get("beats") else "") or story.get("title", "")
    head = head.replace("\n", " ")
    size = 150
    while True:
        hs = text_sprite(head, size=size, kind="black", color="white", max_w=980, upper=True)
        if (hs.a.shape[0] <= 640 and hs.a.shape[1] <= W - 20) or size <= 70:
            break
        size -= 8
    cy = 1180
    blit(f, hs.a, W / 2, cy, 1.0)
    top = cy - hs.a.shape[0] / 2
    tag = (story.get("series") or th["name"]).upper()
    ts = text_sprite(tag, size=34, kind="xb", color="black" if th["id"] != 3 else "black", shadow=False)
    tw, tt = ts.a.shape[1], ts.a.shape[0]
    y = int(top - 40)
    cv2.rectangle(f, (int(W / 2 - tw / 2), y - tt // 2 + 8), (int(W / 2 + tw / 2), y + tt // 2 - 8), C["lime"], -1)
    blit(f, ts.a, W / 2, y, 1.0)
    sub = story.get("title", "")
    if sub and norm(sub) != norm(re.sub(r"\[/?\w+\]", "", head)):
        ss_ = text_sprite(sub, size=46, kind="semi", color="white", max_w=920)
        if ss_.a.shape[0] < 260:
            blit(f, ss_.a, W / 2, cy + hs.a.shape[0] / 2 + ss_.a.shape[0] / 2 + 10, 1.0)
    chs = text_sprite(OV["channel"].upper(), size=36, kind="black", color="lime", shadow=True)
    blit(f, chs.a, W / 2, 1790, 1.0)
    cv2.line(f, (int(W / 2 - 60), 1830), (int(W / 2 + 60), 1830), C["lime"], 4)
    # dấu nhận diện từng mẫu
    if th["id"] == 2:
        lab = text_sprite("BẢN TIN", size=40, kind="black", color="white", shadow=False)
        cv2.rectangle(f, (60, 150), (60 + lab.a.shape[1] + 10, 222), C["red"], -1)
        blit(f, lab.a, 65, 186, 1.0, anchor=(0, 0.5))
    elif th["id"] == 3:
        st = stamp_sprite("HỒ SƠ", color="lime", size=80)
        blit(f, np.ascontiguousarray(np.rot90(st.a, 0)), 820, 300, 1.0)
        f[:90] = 0
        f[H - 90:] = 0
    elif th["id"] == 4:
        for (x, y, dx, dy) in [(48, 140, 1, 1), (W - 48, 140, -1, 1), (48, H - 170, 1, -1), (W - 48, H - 170, -1, -1)]:
            cv2.line(f, (x, y), (x + dx * 80, y), C["lime"], 5)
            cv2.line(f, (x, y), (x, y + dy * 80), C["lime"], 5)
    elif th["id"] == 5:
        cv2.rectangle(f, (36, 36), (W - 36, H - 36), C["lime"], 3)
    Image.fromarray(f).save(out, quality=92)
    return out



# ================================================================== BẢNG SƠ ĐỒ (kiểu "Tình Báo Thị Trường")
# Các beat kind="board" liền nhau dùng chung 1 tấm bảng lớn: camera lướt từ ô này sang ô khác,
# ô cũ vẫn nằm lại, nối bằng mũi tên; beat "overview" lùi ra thấy toàn sơ đồ (+ làm mờ, đặt câu hỏi lớn).
BOARD_BG = (27, 27, 28)
BOARD_GRID = (44, 44, 46)
ICON_MAP = {}
_ICON = {"font": None}
ICON_ALIAS = {
    "money": "banknote", "cash": "banknote", "tien": "banknote", "dollar": "circle-dollar-sign",
    "chart": "chart-line", "growth": "trending-up", "up": "trending-up", "down": "trending-down",
    "bank": "landmark", "government": "landmark", "law": "scale", "home": "house", "house": "house",
    "company": "building-2", "factory": "factory", "ship": "ship", "port": "anchor", "car": "car",
    "phone": "smartphone", "oil": "fuel", "gold": "gem", "warning": "triangle-alert", "risk": "triangle-alert",
    "chain": "link", "broken": "unlink", "people": "users", "person": "user", "user": "user",
    "shop": "store", "store": "store", "food": "utensils", "rice": "wheat", "farm": "tractor",
    "plane": "plane", "truck": "truck", "electric": "zap", "energy": "zap", "fire": "flame",
    "globe": "globe", "world": "globe", "tax": "receipt", "document": "file-text", "contract": "file-signature",
    "time": "clock", "lock": "lock", "shield": "shield", "target": "target", "rocket": "rocket",
    "chip": "cpu", "pig": "piggy-bank", "saving": "piggy-bank", "wallet": "wallet", "card": "credit-card",
    "percent": "percent", "box": "package", "speed": "gauge", "school": "graduation-cap", "health": "heart-pulse",
}


def load_icons():
    """Bộ icon nét mảnh Lucide (dạng font) — tải 1 lần, lỗi thì bỏ icon."""
    if _ICON["font"] is not None:
        return
    _ICON["font"] = False
    d = HERE / "assets" / "lucide"
    try:
        d.mkdir(parents=True, exist_ok=True)
        ttf, css = d / "lucide.ttf", d / "lucide.css"
        for base in ("https://cdn.jsdelivr.net/npm/lucide-static@0.469.0/font/",
                     "https://cdn.jsdelivr.net/npm/lucide-static/font/",
                     "https://unpkg.com/lucide-static/font/"):
            try:
                if not ttf.exists():
                    fetch(base + "lucide.ttf", ttf, tries=2)
                if not css.exists():
                    fetch(base + "lucide.css", css, tries=2)
                break
            except Exception as e:
                print("  icon:", e)
        txt = css.read_text(errors="ignore")
        for m in re.finditer(r'\.icon-([a-z0-9-]+):+before\s*\{\s*content:\s*["\']\\([0-9a-fA-F]+)["\']', txt):
            ICON_MAP[m.group(1)] = chr(int(m.group(2), 16))
        if ICON_MAP:
            _ICON["font"] = str(ttf)
        print("Icon Lucide:", len(ICON_MAP))
    except Exception as e:
        print("Không tải được icon:", e)


def icon_sprite(name, size=96, color="lime"):
    load_icons()
    if not _ICON["font"] or not name:
        return None
    name = str(name).strip().lower().replace(" ", "-").replace("_", "-")
    ch = ICON_MAP.get(name) or ICON_MAP.get(ICON_ALIAS.get(name, "")) or ICON_MAP.get(name.rstrip("s"))
    if not ch:
        return None
    ss = 2
    f = ImageFont.truetype(_ICON["font"], size * ss)
    img = Image.new("RGBA", (int(size * ss * 1.3), int(size * ss * 1.3)), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((img.width / 2, img.height / 2), ch, font=f, fill=col(color) + (255,), anchor="mm")
    bb = img.getbbox()
    if not bb:
        return None
    img = img.crop(bb).resize((max(1, (bb[2] - bb[0]) // ss), max(1, (bb[3] - bb[1]) // ss)), Image.LANCZOS)
    return img


def _glow_frame(w, h, r, color, width=5, fill=(17, 17, 18, 242)):
    pad = 26
    img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    glow = rounded(w, h, r, outline=col(color) + (150,), width=width + 6).filter(ImageFilter.GaussianBlur(10))
    img.alpha_composite(glow, (pad, pad))
    img.alpha_composite(rounded(w, h, r, fill=fill, outline=col(color) + (255,), width=width), (pad, pad))
    return img, pad


def _stack(parts, gap=10):
    """Xếp các ảnh PIL theo chiều dọc, căn giữa."""
    parts = [p for p in parts if p is not None]
    w = max(p.width for p in parts)
    h = sum(p.height for p in parts) + gap * (len(parts) - 1)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    y = 0
    for p in parts:
        img.alpha_composite(p, ((w - p.width) // 2, y))
        y += p.height + gap
    return img


def _txt_img(text, size, kind, color, max_w, shadow=False, upper=False):
    if not text:
        return None
    return Image.fromarray(text_sprite(str(text), size=size, kind=kind, color=color, max_w=max_w,
                                       shadow=shadow, upper=upper).a)


def _sticker(path, h, gray=True, stroke=10):
    """Người đã cắt nền -> sticker viền trắng + bóng đổ (kiểu tư liệu báo chí)."""
    im = Image.open(path).convert("RGBA")
    s = h / im.height
    im = im.resize((max(1, int(im.width * s)), h), Image.LANCZOS)
    if im.width > h * 1.25:
        l = (im.width - int(h * 1.25)) // 2
        im = im.crop((l, 0, l + int(h * 1.25), h))
    if gray:
        rgb = np.array(im.convert("RGB").convert("L"), dtype=np.float32)
        rgb = np.clip((rgb - 128) * 1.22 + 128, 0, 255).astype(np.uint8)
        g = Image.fromarray(rgb).convert("RGBA")
        g.putalpha(im.split()[3])
        im = g
    pad = stroke + 30
    W2, H2 = im.width + pad * 2, im.height + pad * 2
    a = np.zeros((H2, W2), np.uint8)
    a[pad:pad + im.height, pad:pad + im.width] = np.array(im.split()[3])
    a = np.where(a > 110, 255, 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (stroke * 2 + 1, stroke * 2 + 1))
    out_a = cv2.GaussianBlur(cv2.dilate(a, k), (0, 0), 1.0)
    shadow = cv2.GaussianBlur(np.roll(np.roll(out_a, 14, 0), 8, 1), (0, 0), 12)
    canvas = np.zeros((H2, W2, 4), np.uint8)
    canvas[..., 3] = (shadow * 0.75).astype(np.uint8)
    img = Image.fromarray(canvas)
    white = Image.new("RGBA", (W2, H2), (255, 255, 255, 255))
    white.putalpha(Image.fromarray(out_a))
    img.alpha_composite(white)
    img.alpha_composite(im, (pad, pad))
    return img


def _gray_photo(path, w, h, radius=18, border=6, gray=True):
    img = Image.open(path).convert("RGB")
    s = max(w / img.width, h / img.height)
    img = img.resize((math.ceil(img.width * s), math.ceil(img.height * s)), Image.LANCZOS)
    l, t = (img.width - w) // 2, max(0, (img.height - h) // 4)
    img = img.crop((l, t, l + w, t + h))
    if gray:
        g = np.array(img.convert("L"), dtype=np.float32)
        g = np.clip((g - 128) * 1.18 + 128, 0, 255).astype(np.uint8)
        img = Image.fromarray(g).convert("RGB")
    out = rounded(w + border * 2, h + border * 2, radius + border, fill=(255, 255, 255, 255))
    mask = rounded(w, h, radius, fill=(255, 255, 255, 255)).split()[3]
    out.paste(img, (border, border), mask)
    return out


def node_sprite(n, images):
    """Một ô trên bảng → Sprite. n: {'type','label','caption','sub','color','icon','img','value',...}"""
    t = n.get("type", "box")
    color = n.get("color", "lime")
    if color not in C:
        color = "lime"
    label = str(n.get("label", "") or "")
    img_path = images.get(n.get("img")) if n.get("img") else None
    if t == "text":
        return text_sprite(label, size=ival(n.get("size"), 96), kind="black", color="white", max_w=960, upper=True)
    if t == "number":
        val = n.get("_cur", n.get("value", label))
        v = num(val)
        if v is not None:
            v0 = num(n.get("value", label))
            dec = ival(n.get("dec"), 0 if v0 is None or float(v0).is_integer() else 1)
            s = f"{v:,.{dec}f}".replace(",", "#").replace(".", ",").replace("#", ".")
        else:
            s = str(val)
        big = _txt_img(f"{n.get('prefix', '')}{s}{n.get('suffix', '')}", 180, "black", color, 1100, shadow=True)
        cap = _txt_img(n.get("caption"), 42, "semi_i", "white", 860)
        sub = _txt_img(n.get("sub"), 54, "xb", "white", 900, upper=True)
        return Sprite(pil_to_np(_stack([cap, big, sub], gap=0)))
    if t == "bar":
        a = num(n.get("a")) or 30.0
        b = num(n.get("b")) or max(0.0, 100 - a)
        tot = max(a + b, 1e-6)
        bw, bh = 820, 62
        bar = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        wa = int(bw * a / tot)
        bar.alpha_composite(rounded(bw, bh, bh // 2, fill=col("lime") + (255,)))
        left = rounded(max(bh, wa), bh, bh // 2, fill=col("blue") + (255,))
        bar.alpha_composite(left)
        la = _stack([_txt_img(f"{a:g}%", 86, "black", "blue", 380), _txt_img(n.get("a_label"), 34, "semi_i", "white", 360)], 0)
        lb = _stack([_txt_img(f"{b:g}%", 86, "black", "lime", 380), _txt_img(n.get("b_label"), 34, "semi_i", "white", 360)], 0)
        row = Image.new("RGBA", (bw, max(la.height, lb.height)), (0, 0, 0, 0))
        row.alpha_composite(la, (int(min(max(wa / 2 - la.width / 2, 0), bw / 2 - la.width)), 0))
        row.alpha_composite(lb, (int(max(min(wa + (bw - wa) / 2 - lb.width / 2, bw - lb.width), bw / 2)), 0))
        inner = _stack([_txt_img(label, 48, "black", "white", 800, upper=True), bar, row], 20)
        fr, pad = _glow_frame(inner.width + 70, inner.height + 60, 24, "white", 4)
        fr.alpha_composite(inner, (pad + 35, pad + 30))
        return Sprite(pil_to_np(fr))
    if t == "person":
        name = _txt_img(label, 58, "black", "white" if color == "lime" else color, 640)
        cap = _txt_img(n.get("caption"), 38, "semi_i", "white", 640)
        cut = images.get(str(n.get("img")) + "__cut") if n.get("img") else None
        if cut and Path(cut).exists():
            pic = _sticker(cut, 470, gray=n.get("gray", True))
        elif img_path and Path(img_path).exists():
            pic = _gray_photo(img_path, 380, 430, gray=n.get("gray", True))
        else:
            pic = Image.fromarray(person_sprite(190, "white" if color == "lime" else color).a)
        tag = None
        if n.get("sub"):
            st = _txt_img(n["sub"], 36, "xb", "black", 600)
            tag = rounded(st.width + 24, st.height + 4, 6, fill=col(color) + (255,))
            tag.alpha_composite(st, (12, 2))
        return Sprite(pil_to_np(_stack([pic, cap, name, tag], gap=4)))
    if t == "photo":
        if not (img_path and Path(img_path).exists()):
            n = dict(n, type="box")
            return node_sprite(n, images)
        pic = _gray_photo(img_path, ival(n.get("w"), 760), ival(n.get("h"), 500), radius=6, border=9,
                          gray=n.get("gray", False))
        cap = _txt_img(label, 50, "black", color, 820)
        sub = _txt_img(n.get("caption"), 38, "semi_i", "white", 820)
        return Sprite(pil_to_np(_stack([pic, cap, sub], gap=6)))
    # box (mặc định): icon + chú thích nghiêng + nhãn đậm + dòng phụ
    lab_color = color if color != "white" else "lime"
    icon = icon_sprite(n.get("icon"), 116, lab_color)
    cap = _txt_img(n.get("caption"), 38, "semi_i", "white", 720)
    size = ival(n.get("size"), 74)
    lab = _txt_img(label, size, "black", lab_color, 740, upper=n.get("upper", True))
    while lab is not None and lab.height > size * 2.6 and size > 46:
        size -= 6
        lab = _txt_img(label, size, "black", lab_color, 740, upper=n.get("upper", True))
    sub = _txt_img(n.get("sub"), 34, "xb", n.get("sub_color", "red" if color != "red" else "white"), 720,
                   upper=True)
    inner = _stack([icon, cap, lab, sub], gap=4)
    bw = max(inner.width + 84, 470)
    bh = inner.height + 64
    fr, pad = _glow_frame(bw, bh, 26, color if color != "white" else "white", 5)
    fr.alpha_composite(inner, (pad + (bw - inner.width) // 2, pad + 32))
    return Sprite(pil_to_np(fr))


DIRS = {"down": (0, 1), "up": (0, -1), "right": (1, 0), "left": (-1, 0)}


class Board:
    GAP = 170

    def __init__(self, beats, images):
        self.beats = beats
        self.nodes, self.byid = [], {}
        last = None
        for b in beats:
            specs = [x for x in (b.spec.get("nodes") or []) if isinstance(x, dict)]
            b.bnodes = []
            n_sp = max(1, len(specs))
            for k, ns in enumerate(specs):
                try:
                    spr = node_sprite(ns, images)
                except Exception as e:
                    print(f"  ! ô '{ns.get('label')}' lỗi ({e}); dùng ô chữ")
                    spr = node_sprite({"type": "box", "label": ns.get("label") or "…"}, images)
                fr = ns.get("from", "prev")
                parent = last if fr in (None, "", "prev") else self.byid.get(str(fr), last)
                if fr == "root":
                    parent = None
                auto = 0.06 + 0.8 * k / n_sp
                t = b.start + b.when(ns.get("cue") or {"auto": auto}, auto)
                if k == 0:                           # ô đầu tiên của mỗi cảnh hiện ngay, không để bảng trống
                    t = min(t, b.start + LEAD + 0.12 * b.speech)
                node = {"spec": ns, "spr": spr, "w": spr.a.shape[1] - 40, "h": spr.a.shape[0] - 40,
                        "parent": parent, "dir": ns.get("dir", "down") if ns.get("dir") in DIRS else "down",
                        "beat": b, "t": t, "type": ns.get("type", "box"),
                        "line": "red" if (ns.get("line") == "red" or ns.get("color") == "red") else "white"}
                if node["type"] == "number" and num(ns.get("value", ns.get("label"))) not in (None, 0):
                    node["count"] = num(ns.get("value", ns.get("label")))
                self.nodes.append(node)
                b.bnodes.append(node)
                if ns.get("id"):
                    self.byid[str(ns["id"])] = node
                last = node
            self._place(b.bnodes)
        self._camera_keys()

    # ---------- bố cục
    def _overlap(self, node, x, y):
        for o in self.nodes:
            if o is node or "x" not in o:
                continue
            if abs(o["x"] - x) < (o["w"] + node["w"]) / 2 + 50 and abs(o["y"] - y) < (o["h"] + node["h"]) / 2 + 50:
                return True
        return False

    def _place(self, group):
        groups = {}
        for nd in group:
            groups.setdefault((id(nd["parent"]), nd["dir"]), []).append(nd)
        for (_, d), sibs in groups.items():
            p = sibs[0]["parent"]
            dx, dy = DIRS[d]
            if p is None:
                placed = [o for o in self.nodes if "x" in o]
                if placed:
                    x0 = max(o["x"] + o["w"] / 2 for o in placed) + self.GAP * 2
                    y0 = min(o["y"] - o["h"] / 2 for o in placed)
                    base = (x0 + sibs[0]["w"] / 2, y0 + sibs[0]["h"] / 2)
                else:
                    base = (0.0, 0.0)
                dx, dy = 0, 1
                px, py, ph, pw = base[0], base[1] - sibs[0]["h"] / 2 - self.GAP, 0, 0
            else:
                px, py, pw, ph = p["x"], p["y"], p["w"], p["h"]
            if dy:
                total = sum(s["w"] for s in sibs) + 70 * (len(sibs) - 1)
                cx = px - total / 2
                mh = max(s["h"] for s in sibs)
                y = py + dy * (ph / 2 + self.GAP + mh / 2)
                for s in sibs:
                    s["x"], s["y"] = cx + s["w"] / 2, y
                    cx += s["w"] + 70
            else:
                total = sum(s["h"] for s in sibs) + 60 * (len(sibs) - 1)
                cy = py - total / 2
                mw = max(s["w"] for s in sibs)
                x = px + dx * (pw / 2 + self.GAP + mw / 2)
                for s in sibs:
                    s["x"], s["y"] = x, cy + s["h"] / 2
                    cy += s["h"] + 60
            for _ in range(30):           # đẩy ra xa đến khi hết chồng lên ô cũ
                if not any(self._overlap(s, s["x"], s["y"]) for s in sibs):
                    break
                for s in sibs:
                    if dx:
                        s["x"] += dx * 120
                    else:
                        s["y"] += (dy or 1) * 120
            for s in sibs:
                s["pts"] = self._edge(s) if s["parent"] is not None else None

    def _edge(self, n):
        p = n["parent"]
        d = n["dir"]
        if d in ("down", "up"):
            sgn = 1 if d == "down" else -1
            a = (p["x"], p["y"] + sgn * p["h"] / 2)
            b = (n["x"], n["y"] - sgn * n["h"] / 2)
            if abs(a[0] - b[0]) < 8:
                return [a, (a[0], b[1])]
            my = (a[1] + b[1]) / 2
            return [a, (a[0], my), (b[0], my), b]
        sgn = 1 if d == "right" else -1
        a = (p["x"] + sgn * p["w"] / 2, p["y"])
        b = (n["x"] - sgn * n["w"] / 2, n["y"])
        if abs(a[1] - b[1]) < 8:
            return [a, (b[0], a[1])]
        mx = (a[0] + b[0]) / 2
        return [a, (mx, a[1]), (mx, b[1]), b]

    # ---------- camera
    @staticmethod
    def _bbox(nodes):
        x0 = min(n["x"] - n["w"] / 2 for n in nodes)
        x1 = max(n["x"] + n["w"] / 2 for n in nodes)
        y0 = min(n["y"] - n["h"] / 2 for n in nodes)
        y1 = max(n["y"] + n["h"] / 2 for n in nodes)
        return x0, y0, x1, y1

    def _fit(self, nodes, fw, fh, zmax):
        x0, y0, x1, y1 = self._bbox(nodes)
        z = min(W * fw / max(x1 - x0, 1), H * fh / max(y1 - y0, 1), zmax)
        return (x0 + x1) / 2, (y0 + y1) / 2, max(0.18, z)

    def _camera_keys(self):
        """Camera bám theo từng ô (hoặc nhóm ô rẽ nhánh) ngay lúc nó hiện, như kênh mẫu."""
        self.keys = []
        seen = []
        for b in self.beats:
            if b.spec.get("overview") or not b.bnodes:
                seen += b.bnodes
                if seen:
                    cx, cy, z = self._fit(seen, 0.88, 0.62, 0.95)
                    self.keys.append((b.start - 0.1, cx, cy, z))
                continue
            groups = []
            for n in sorted(b.bnodes, key=lambda q: q["t"]):
                g = next((g for g in groups if g[0]["parent"] is n["parent"] and g[0]["dir"] == n["dir"]
                          and n["parent"] is not None), None)
                if g:
                    g.append(n)
                else:
                    groups.append([n])
            for g in groups:
                foc = list(g) + ([g[0]["parent"]] if g[0]["parent"] is not None else [])
                cx, cy, z = self._fit(foc, 0.88, 0.5, 1.3)
                if z < 0.82:                       # cha ở quá xa: chỉ đóng khung nhóm mới cho to, rõ
                    cx, cy, z = self._fit(list(g), 0.86, 0.5, 1.3)
                t = min(n["t"] for n in g) - 0.45
                if self.keys and t < self.keys[-1][0] + 0.9:
                    t = self.keys[-1][0] + 0.9 if g is not groups[0] else max(t, self.keys[-1][0] + 0.3)
                self.keys.append((t, cx, cy, z))
                for n in g:
                    n["t"] = max(n["t"], t + 0.35)
            seen += b.bnodes
        if not self.keys:
            self.keys.append((0.0, 0.0, 0.0, 1.0))

    def camera(self, T):
        idx = 0
        for i, k in enumerate(self.keys):
            if k[0] <= T:
                idx = i
        cur = self.keys[idx]
        cx, cy, z = cur[1], cur[2], cur[3]
        if idx > 0 and T < cur[0] + 0.85:
            pa = self.keys[idx - 1]
            k = e_io((T - cur[0]) / 0.85)
            zl = math.exp(lerp(math.log(pa[3]), math.log(cur[3]), k))      # zoom theo log cho mượt
            dist = math.hypot(cur[1] - pa[1], cur[2] - pa[2])
            zl *= 1 - 0.18 * math.sin(math.pi * k) * min(1, dist / 900)  # đi xa thì hơi lùi ra giữa chừng
            cx, cy, z = lerp(pa[1], cur[1], k), lerp(pa[2], cur[2], k), zl
        z *= 1 + 0.025 * clamp((T - cur[0]) / 6)
        return cx, cy, z

    def _motion_blur(self, f, T, cx, cy, z):
        """Nhòe chuyển động khi camera lia / zoom nhanh (lực quán tính như After Effects)."""
        px, py, pz = self.camera(T - 1 / FPS)
        dx, dy = (cx - px) * z, (cy - py) * z
        sp = math.hypot(dx, dy)
        dz = abs(math.log(max(z, 1e-6) / max(pz, 1e-6)))
        if sp > 7:
            L = int(min(45, sp * 0.45)) // 2 * 2 + 1
            ker = np.zeros((L, L), np.float32)
            ang = math.atan2(dy, dx)
            c = L // 2
            cv2.line(ker, (int(c - c * math.cos(ang)), int(c - c * math.sin(ang))),
                     (int(c + c * math.cos(ang)), int(c + c * math.sin(ang))), 1.0, 1)
            ker /= max(ker.sum(), 1e-6)
            sm = cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            sm = cv2.resize(cv2.filter2D(sm, -1, ker), (W, H), interpolation=cv2.INTER_LINEAR)
            w = clamp((sp - 7) / 25)
            f = cv2.addWeighted(f, 1 - w, sm, w, 0)
        if dz > 0.012:
            f = zoom_blur(f, clamp(dz * 9))
        return f

    # ---------- vẽ
    def frame(self, T, beat):
        cx, cy, z = self.camera(T)
        f = np.empty((H, W, 3), np.uint8)
        f[:] = BOARD_BG
        oy = H * 0.47

        def S(x, y):
            return W / 2 + (x - cx) * z, oy + (y - cy) * z
        sp = 110 * z
        while sp < 28:
            sp *= 2
        x = (W / 2 - cx * z) % sp
        while x < W:
            cv2.line(f, (int(x), 0), (int(x), H), BOARD_GRID, 1)
            x += sp
        y = (oy - cy * z) % sp
        while y < H:
            cv2.line(f, (0, int(y)), (W, int(y)), BOARD_GRID, 1)
            y += sp
        th = max(2, int(round(5 * z)))
        for n in self.nodes:                       # mũi tên nối
            if not n["pts"]:
                continue
            p = clamp((T - (n["t"] - 0.45)) / 0.42)
            if p <= 0:
                continue
            pts = [S(*q) for q in n["pts"]]
            segs = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
            tot = sum(segs) or 1
            left = tot * e_out(p)
            colr = C["red"] if n["line"] == "red" else (235, 235, 235)
            out = [pts[0]]
            for (a, b), L in zip(zip(pts, pts[1:]), segs):
                if left <= 0:
                    break
                r = min(1, left / max(L, 1e-6))
                out.append((lerp(a[0], b[0], r), lerp(a[1], b[1], r)))
                left -= L
            arr = np.array([[int(px), int(py)] for px, py in out], np.int32)
            cv2.polylines(f, [arr], False, colr, th, cv2.LINE_AA)
            if p >= 0.98 and len(out) >= 2:
                (ax, ay), (bx, by) = out[-2], out[-1]
                ang = math.atan2(by - ay, bx - ax)
                L = 18 * z + 6
                tri = np.array([[bx, by], [bx - L * math.cos(ang - 0.45), by - L * math.sin(ang - 0.45)],
                                [bx - L * math.cos(ang + 0.45), by - L * math.sin(ang + 0.45)]], np.int32)
                cv2.fillPoly(f, [tri], colr, cv2.LINE_AA)
        for n in self.nodes:                       # các ô
            k = T - n["t"]
            if k < 0:
                continue
            sx, sy = S(n["x"], n["y"])
            hw, hh = n["spr"].a.shape[1] * z / 2, n["spr"].a.shape[0] * z / 2
            if sx + hw < 0 or sx - hw > W or sy + hh < 0 or sy - hh > H:
                continue
            pop = 0.82 + 0.18 * e_back(k / 0.38) if k < 0.38 else 1.0
            alpha = clamp(k / 0.16)
            s = z * pop
            rgba = n["spr"].a
            if n.get("count") and k < 1.15:          # số nhảy tăng dần
                v = n["count"] * e_out(k / 1.15)
                if float(n["count"]).is_integer() and abs(n["count"]) >= 10:
                    v = round(v)
                try:
                    rgba = node_sprite(dict(n["spec"], _cur=v), {}).a
                except Exception:
                    rgba = n["spr"].a
            if n["type"] == "text" and n["spr"].lines and k < 1.2:
                rgba = n["spr"].revealed(min(1.0, k * 32 / max(n["spr"].n, 1)))
                alpha = 1.0
                s = z
            key = round(s, 3)
            if n.get("_ck") == key and rgba is n["spr"].a:
                img = n["_ci"]
            else:
                img = cv2.resize(rgba, (max(1, int(rgba.shape[1] * s)), max(1, int(rgba.shape[0] * s))),
                                 interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                if rgba is n["spr"].a:
                    n["_ck"], n["_ci"] = key, img
            blit(f, img, sx, sy, 1.0, alpha)
        f = self._motion_blur(f, T, cx, cy, z)
        f = cv2.multiply(f, vignette(), scale=1 / 255)
        ov = beat.spec.get("overlay")
        if ov:                                     # làm mờ bảng + câu hỏi lớn
            t0 = beat.start + beat.when(beat.spec.get("overlay_cue") or {"auto": 0.08}, 0.08)
            k = clamp((T - t0) / 0.45)
            if k > 0:
                sm = cv2.resize(f, (W // 6, H // 6), interpolation=cv2.INTER_AREA)
                sm = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 2.2 * k + 0.1), (W, H), interpolation=cv2.INTER_LINEAR)
                f = cv2.addWeighted(f, 1 - k, sm, k * 0.72, 0)
                if not hasattr(beat, "_ovspr"):
                    beat._ovspr = text_sprite(ov, size=92, kind="black", color="white", max_w=900, upper=True)
                spr = beat._ovspr
                p = clamp((T - t0 - 0.15) * 30 / max(spr.n, 1))
                blit(f, spr.revealed(p), W / 2, H * 0.44, 1.0, 1.0)
        return f


# ================================================================== QUẢ ĐỊA CẦU 3D
_GLOBE = {}


def globe_texture():
    """Ảnh vệ tinh NASA (equirect) đã chỉnh tối cho quả địa cầu; lưu .npy để tiến trình con đọc chung."""
    if "tex" in _GLOBE:
        return _GLOBE["tex"]
    p = sat_dir() / "globe.npy"
    if p.exists():
        _GLOBE["tex"] = np.load(p, mmap_mode="r")
        return _GLOBE["tex"]
    tex = None
    try:
        if not SAT_SRC.exists():
            SAT_SRC.parent.mkdir(parents=True, exist_ok=True)
            fetch(SAT_URL, SAT_SRC, timeout=300)
        src = cv2.imread(str(SAT_SRC), cv2.IMREAD_COLOR)
        src = cv2.resize(cv2.cvtColor(src, cv2.COLOR_BGR2RGB), (4096, 2048), interpolation=cv2.INTER_AREA)
        tex = _grade_sat(src)
    except Exception as e:
        print("Quả địa cầu: không có ảnh vệ tinh, dùng màu phẳng:", e)
        tex = np.full((1024, 2048, 3), (22, 34, 44), np.uint8)
        polys = load_map()
        for iso, pts, _ in polys:
            q = np.empty(pts.shape, np.int32)
            q[:, 0] = ((pts[:, 0] + 180) % 360) / 360 * 2048 * 4
            lat = np.degrees(2 * np.arctan(np.exp(np.radians(-pts[:, 1]))) - np.pi / 2)
            q[:, 1] = (90 - lat) / 180 * 1024 * 4
            cv2.fillPoly(tex, [q], (52, 60, 66), cv2.LINE_AA, shift=2)
    sat_dir().mkdir(parents=True, exist_ok=True)
    np.save(p, tex)
    _GLOBE["tex"] = np.load(p, mmap_mode="r")
    return _GLOBE["tex"]


def _vec(lon, lat):
    lo, la = math.radians(lon), math.radians(lat)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


class GlobeBG:
    """Quả cầu 2.5D xoay từ điểm A sang B, quỹ đạo cong nét đứt, sóng radar ở điểm đích."""

    def __init__(self, spec, beat):
        self.s = spec
        self.dur = max(beat.dur, 1.0)
        self.beat = beat
        self.tex = globe_texture()
        a, b = spec["from"], spec["to"]
        self.A, self.B = (num(a["lon"]), num(a["lat"])), (num(b["lon"]), num(b["lat"]))
        self.r = int(spec.get("r", 440))
        self.cx, self.cy = W // 2, int(spec.get("cy", 1010))
        self.lat0 = math.radians(clamp((self.A[1] + self.B[1]) / 2, -20, 40))
        n = self.r * 2 + 1
        yy, xx = np.mgrid[-self.r:self.r + 1, -self.r:self.r + 1].astype(np.float32)
        x, y = xx / self.r, -yy / self.r
        rho = np.sqrt(x * x + y * y)
        self.mask = (rho <= 1.0)
        rho_c = np.clip(rho, 1e-6, 1.0)
        c = np.arcsin(rho_c)
        sc, cc = np.sin(c), np.cos(c)
        s0, c0 = math.sin(self.lat0), math.cos(self.lat0)
        phi = np.arcsin(np.clip(cc * s0 + y * sc * c0 / rho_c, -1, 1))
        dlam = np.arctan2(x * sc, rho_c * cc * c0 - y * sc * s0)
        th, tw = self.tex.shape[:2]
        self.mapy = ((np.pi / 2 - phi) / np.pi * th).astype(np.float32)
        self.dlam = np.degrees(dlam).astype(np.float32)
        shade = (0.32 + 0.68 * cc) * self.mask
        self.shade = shade.astype(np.float32)[..., None]
        # quầng khí quyển
        ring = np.zeros((n + 120, n + 120), np.float32)
        cv2.circle(ring, (n // 2 + 60, n // 2 + 60), self.r + 4, 1.0, 10, cv2.LINE_AA)
        self.halo = cv2.GaussianBlur(ring, (0, 0), 18)
        self.hl = set(spec.get("highlight") or [])
        self.polys = [(iso, pts) for iso, pts, _ in load_map() if iso in self.hl] if self.hl else []
        self.grid = None

    def lon0(self, t):
        k = e_io(clamp((t - 0.15) / max(0.6, self.dur * 0.55)))
        a, b = self.A[0], self.B[0]
        d = ((b - a + 540) % 360) - 180
        mid = a + d * 0.5
        return lerp(a, mid, k) + 4 * t / self.dur

    def proj(self, v, lon0):
        """vector 3D -> (x, y màn hình, z sâu)."""
        lo = math.radians(lon0)
        x1 = -v[0] * math.sin(lo) + v[1] * math.cos(lo)
        y0 = v[0] * math.cos(lo) + v[1] * math.sin(lo)
        s0, c0 = math.sin(self.lat0), math.cos(self.lat0)
        yv = -y0 * s0 + v[2] * c0
        zv = y0 * c0 + v[2] * s0
        return self.cx + x1 * self.r, self.cy - yv * self.r, zv

    def render(self, t, dur, cam):
        f = np.empty((H, W, 3), np.uint8)
        f[:] = BOARD_BG
        sp = 110
        for gx in range(0, W, sp):
            cv2.line(f, (gx, 0), (gx, H), BOARD_GRID, 1)
        for gy in range(0, H, sp):
            cv2.line(f, (0, gy), (W, gy), BOARD_GRID, 1)
        lon0 = self.lon0(t)
        th, tw = self.tex.shape[:2]
        mapx = np.mod((self.dlam + lon0 + 180.0) / 360.0 * tw, tw).astype(np.float32)
        sph = cv2.remap(np.asarray(self.tex), mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        sph = (sph * self.shade).astype(np.uint8)
        r = self.r
        x0, y0 = self.cx - r, self.cy - r
        roi = f[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
        m = self.mask[..., None]
        roi[:] = np.where(m, sph, roi)
        # quầng sáng
        hx0, hy0 = x0 - 60, y0 - 60
        hroi = f[hy0:hy0 + self.halo.shape[0], hx0:hx0 + self.halo.shape[1]]
        hc = np.array(col(self.s.get("glow", "blue")), np.float32) * 0.55
        hroi[:] = np.clip(hroi + self.halo[..., None] * hc, 0, 255).astype(np.uint8)
        # đường biên nước được chọn
        prog = clamp((t - 0.1) / 1.2)
        for iso, pts in self.polys:
            lat = np.degrees(2 * np.arctan(np.exp(np.radians(-pts[:, 1]))) - np.pi / 2)
            lo, la = np.radians(pts[:, 0]), np.radians(lat)
            vx, vy, vz = np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)
            l0 = math.radians(lon0)
            x1 = -vx * math.sin(l0) + vy * math.cos(l0)
            yy0 = vx * math.cos(l0) + vy * math.sin(l0)
            s0, c0 = math.sin(self.lat0), math.cos(self.lat0)
            yv = -yy0 * s0 + vz * c0
            zv = yy0 * c0 + vz * s0
            if zv.max() < 0:
                continue
            q = np.stack([self.cx + x1 * r, self.cy - yv * r], 1)
            q = q[: max(2, int(len(q) * prog))]
            vis = zv[: len(q)] > 0
            colr = C["lime"] if iso == "VNM" else (240, 240, 240)
            seg = []
            for pt, vv in zip(q, vis):
                if vv:
                    seg.append(pt)
                elif len(seg) > 1:
                    cv2.polylines(f, [np.int32(np.array(seg) * 4)], False, colr, 2, cv2.LINE_AA, shift=2)
                    seg = []
                else:
                    seg = []
            if len(seg) > 1:
                cv2.polylines(f, [np.int32(np.array(seg) * 4)], False, colr, 2, cv2.LINE_AA, shift=2)
        # quỹ đạo cong
        va, vb = _vec(*self.A), _vec(*self.B)
        om = math.acos(clamp(float(va @ vb), -1, 1))
        ka = clamp((t - self.dur * 0.3) / max(0.8, self.dur * 0.4))
        colr = col(self.s.get("color", "red"))
        pts = []
        for u in np.linspace(0, e_io(ka), 90):
            if om < 1e-4:
                v = va
            else:
                v = (math.sin((1 - u) * om) * va + math.sin(u * om) * vb) / math.sin(om)
            v = v * (1 + 0.22 * math.sin(math.pi * u) * min(1, om))
            pts.append(self.proj(v, lon0))
        if len(pts) > 1:
            glow = np.zeros((H // 4, W // 4, 3), np.uint8)
            for i in range(0, len(pts) - 1, 2):
                (x1_, y1_, z1), (x2_, y2_, z2) = pts[i], pts[i + 1]
                if z1 < -0.15 and math.hypot(x1_ - self.cx, y1_ - self.cy) < r:
                    continue
                cv2.line(f, (int(x1_), int(y1_)), (int(x2_), int(y2_)), colr, 4, cv2.LINE_AA)
                cv2.line(glow, (int(x1_ / 4), int(y1_ / 4)), (int(x2_ / 4), int(y2_ / 4)), colr, 3, cv2.LINE_AA)
            glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 3), (W, H))
            f = cv2.add(f, glow)
            hx, hy, _ = pts[-1]
            if ka < 1:
                cv2.circle(f, (int(hx), int(hy)), 11, (255, 255, 255), -1, cv2.LINE_AA)
        # ghim + sóng radar
        for i, (p, nm) in enumerate(((self.A, self.s["from"].get("name", "")), (self.B, self.s["to"].get("name", "")))):
            x, y, z = self.proj(_vec(*p), lon0)
            if z <= 0.02:
                continue
            ap = clamp((t - (0.2 if i == 0 else self.dur * 0.3 + max(0.8, self.dur * 0.4))) / 0.3)
            if ap <= 0:
                continue
            cv2.circle(f, (int(x), int(y)), int(10 * e_back(ap)), colr if i else (255, 255, 255), -1, cv2.LINE_AA)
            if i == 1:
                for k in range(3):
                    ph = ((t * 0.9 + k / 3) % 1.0)
                    rr = int(16 + 120 * ph)
                    ov = f.copy()
                    cv2.circle(ov, (int(x), int(y)), rr, colr, 3, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.8 * (1 - ph), f, 1 - 0.8 * (1 - ph), 0, f)
            if nm:
                if not hasattr(self, "_lab"):
                    self._lab = {}
                if nm not in self._lab:
                    self._lab[nm] = text_sprite(nm, size=40, kind="xbi", color="white", shadow=True).a
                blit(f, self._lab[nm], x, y - 46, 1.0, ap)
        return cv2.multiply(f, vignette(), scale=1 / 255)


# ================================================================== CHIA ĐÔI MÀN HÌNH CHÉO
class Split(El):
    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.sides = []
        images = beat.images
        for k, side in enumerate((spec.get("left") or {}, spec.get("right") or {})):
            p = images.get(side.get("img")) if side.get("img") else None
            if p and Path(p).exists():
                im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                s = max(W / im.shape[1], H / im.shape[0])
                im = cv2.resize(im, (math.ceil(im.shape[1] * s), math.ceil(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
                y0, x0 = (im.shape[0] - H) // 2, (im.shape[1] - W) // 2
                im = im[y0:y0 + H, x0:x0 + W]
                g = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
                im = cv2.convertScaleAbs(cv2.addWeighted(g, 0.75, im, 0.25, 0), alpha=0.7)
            else:
                im = np.empty((H, W, 3), np.uint8)
                im[:] = (30, 30, 32) if k == 0 else (24, 24, 26)
                pc = person_sprite(260, side.get("color", "lime" if k == 0 else "red")).a
                blit(im, pc, W * (0.26 if k == 0 else 0.76), H * (0.55 if k == 0 else 0.42), 1.0, 0.9)
            colr = side.get("color", "lime" if k == 0 else "red")
            lab = _stack([_txt_img(side.get("caption"), 40, "semi_i", "white", 460),
                          _txt_img(side.get("label", ""), 78, "black", colr, 500, upper=True)], 2)
            self.sides.append((im, pil_to_np(lab) if lab is not None else None, colr))
        poly_l = np.array([[0, 0], [W * 0.66, 0], [W * 0.34, H], [0, H]], np.int32)
        ml = np.zeros((H, W), np.uint8)
        cv2.fillPoly(ml, [poly_l], 255, cv2.LINE_AA)
        self.ml = (ml.astype(np.float32) / 255)[..., None]
        self.vs = text_sprite("VS", size=110, kind="black", color="white", shadow=True).a

    def sfx(self):
        return [(self.t0, "whoosh"), (self.t0 + 0.35, "whoosh"), (self.t0 + 0.7, "stamp")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        kl, kr = e_out(clamp(pin / 0.45)), e_out(clamp((pin - 0.3) / 0.45))
        L = np.roll(self.sides[0][0], -int((1 - kl) * W), axis=1)
        R = np.roll(self.sides[1][0], int((1 - kr) * W), axis=1)
        if kl < 1:
            L[:, W - int((1 - kl) * W):] = f[:, W - int((1 - kl) * W):]
        if kr < 1:
            R[:, :int((1 - kr) * W)] = f[:, :int((1 - kr) * W)]
        out = (L * self.ml + R * (1 - self.ml)).astype(np.uint8)
        f[:] = out
        if kr > 0.6:
            a = clamp((kr - 0.6) / 0.4)
            glow = np.zeros((H // 4, W // 4, 3), np.uint8)
            cv2.line(glow, (int(W * 0.66 / 4), 0), (int(W * 0.34 / 4), H // 4), (255, 255, 255), 3, cv2.LINE_AA)
            glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 4), (W, H))
            cv2.addWeighted(f, 1.0, glow, 0.8 * a, 0, f)
            cv2.line(f, (int(W * 0.66), 0), (int(W * 0.34), H), (255, 255, 255), 6, cv2.LINE_AA)
        for k, (im, lab, colr) in enumerate(self.sides):
            kk = kl if k == 0 else kr
            if lab is not None and kk > 0.5:
                x, y = (W * 0.27, H * 0.22) if k == 0 else (W * 0.73, H * 0.80)
                blit(f, lab, x, y + 40 * (1 - e_out((kk - 0.5) * 2)), 1.0, clamp((kk - 0.5) * 3) * (1 - pout))
        vk = clamp((pin - 0.7) / 0.25)
        if vk > 0:
            blit(f, self.vs, W / 2, H / 2, 2.2 - 1.2 * e_out(vk), clamp(vk * 3) * (1 - pout))


# ================================================================== HỒ SƠ GIẤY RÁCH
def torn_paper(w, h, seed=3):
    rng = np.random.default_rng(seed)
    pad = 40
    img = np.zeros((h + pad * 2, w + pad * 2, 4), np.uint8)
    top = [(pad + x, pad + rng.integers(-6, 7)) for x in range(0, w + 1, 18)]
    right = [(pad + w + rng.integers(-5, 6), pad + y) for y in range(0, h + 1, 22)]
    bot = [(pad + x, pad + h + rng.integers(-14, 15)) for x in range(w, -1, -14)]   # mép dưới rách mạnh
    left = [(pad + rng.integers(-5, 6), pad + y) for y in range(h, -1, -22)]
    poly = np.array(top + right + bot + left, np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
    noise = rng.normal(0, 1, (img.shape[0] // 3, img.shape[1] // 3)).astype(np.float32)
    noise = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 1.5), (img.shape[1], img.shape[0]))
    base = np.clip(236 + noise * 7, 200, 255)
    img[..., 0] = base
    img[..., 1] = np.clip(base - 4, 0, 255)
    img[..., 2] = np.clip(base - 14, 0, 255)
    img[..., 3] = mask
    sh = np.zeros_like(img)
    sh[..., 3] = cv2.GaussianBlur(np.roll(mask, (14, 8), (0, 1)), (0, 0), 12) * 0.7
    out = Image.fromarray(sh)
    out.alpha_composite(Image.fromarray(img))
    return out, pad


class Dossier(El):
    """Tờ hồ sơ giấy rách: tiêu đề + các dòng hiện lần lượt (gõ chữ)."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        items = [it if isinstance(it, dict) else {"label": str(it)} for it in (spec.get("items") or [])][:5]
        w = 880
        rows = []
        fnt = font("xb", 44)
        for i, it in enumerate(items):
            rows.append(_txt_img(f"{i + 1:02d}   {it.get('label', '')}", 44, "xb", "black", w - 120))
        head = _txt_img(spec.get("head", "HỒ SƠ"), 34, "xb", "red", w - 100, upper=True)
        ttl = _txt_img(spec.get("heading", ""), 66, "black", "black", w - 100, upper=True)
        hgt = 120 + (head.height if head else 0) + (ttl.height + 30 if ttl else 0) + sum(r.height + 34 for r in rows) + 60
        paper, pad = torn_paper(w, hgt, seed=len(spec.get("heading", "")) + 7)
        d = ImageDraw.Draw(paper)
        y = pad + 60
        if head:
            paper.alpha_composite(head, (pad + 56, y))
            y += head.height + 6
            d.line((pad + 56, y, pad + w - 56, y), fill=(200, 40, 40, 255), width=3)
            y += 20
        if ttl:
            paper.alpha_composite(ttl, (pad + 56, y))
            y += ttl.height + 30
        self.rows = []
        for r in rows:
            self.rows.append((pad + 56, y, r))
            y += r.height + 34
        self.paper = pil_to_np(paper)
        self.rows_np = [(x, yy, pil_to_np(r)) for x, yy, r in self.rows]
        self.cues = [beat.when(it.get("cue") or {"auto": 0.06 + 0.5 * i / max(1, len(items))},
                               0.06 + 0.5 * i / max(1, len(items))) for i, it in enumerate(items)]
        self.rot = float(spec.get("rot", -2.5))

    def sfx(self):
        return [(self.t0, "paper")] + [(c, "pop") for c in self.cues]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        a = self.paper.copy()
        for (x, y, r), c in zip(self.rows_np, self.cues):
            k = clamp((t - c) / 0.35)
            if k <= 0:
                continue
            ww = max(1, int(r.shape[1] * k))
            sub = r[:, :ww]
            h_, w_ = sub.shape[:2]
            roi = a[y:y + h_, x:x + w_]
            al = sub[..., 3:4].astype(np.float32) / 255
            roi[..., :3] = (roi[..., :3] * (1 - al) + sub[..., :3] * al).astype(np.uint8)
        k = e_back(clamp(pin / 0.5), 1.1)
        if self.rot:
            hh, ww = a.shape[:2]
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), self.rot * (1.6 - 0.6 * k), 1)
            a = cv2.warpAffine(a, M, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        sx, sy, z = self.screen(cam)
        blit(f, a, sx, sy + 260 * (1 - k), z * self.scale, clamp(pin / 0.15) * (1 - pout))


ELEMENTS.update({"split": Split, "dossier": Dossier})



# ================================================================== KIỂU "NGƯỜI QUAN SÁT" (nqs.kinhte)
# nền giấy kem / xanh xám, dòng thời gian dọc, ô số liệu cam, vật thể trên đĩa cam, sơ đồ toả nhánh, chú thích thanh cam
PAPER_TONES = {"cream": (236, 230, 218), "sage": (201, 211, 192), "light": (233, 232, 228), "dark": (24, 24, 26)}
INK = (28, 28, 30)
_PAPER = {}


def paper_image(tone="cream"):
    if tone in _PAPER:
        return _PAPER[tone]
    c = np.array(PAPER_TONES.get(tone, PAPER_TONES["cream"]), np.float32)
    bw, bh = int(W * 1.25), int(H * 1.25)
    rng = np.random.default_rng(5)
    n = cv2.resize(rng.normal(0, 1, (bh // 3, bw // 3)).astype(np.float32), (bw, bh))
    img = np.clip(c[None, None, :] + n[..., None] * 3.0, 0, 255).astype(np.uint8)
    _PAPER[tone] = img
    return img


def _ink(tone):
    return "white" if tone == "dark" else INK


def _np(img):
    return pil_to_np(img) if isinstance(img, Image.Image) else img


def _alpha_over(dst, src, x, y, a=1.0):
    """Dán RGBA src lên dst RGBA (numpy) tại (x, y)."""
    h, w = src.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    d = dst[y0:y1, x0:x1].astype(np.float32)
    al = s[..., 3:4] / 255 * a
    d[..., :3] = d[..., :3] * (1 - al) + s[..., :3] * al
    d[..., 3:4] = np.maximum(d[..., 3:4], al * 255)
    dst[y0:y1, x0:x1] = d.astype(np.uint8)


def _photo_card(path, w, h, border=6, color=None, radius=14):
    """Ảnh màu bo góc, viền cam mảnh (kiểu khung ảnh của kênh)."""
    img = Image.open(path).convert("RGB")
    s = max(w / img.width, h / img.height)
    img = img.resize((math.ceil(img.width * s), math.ceil(img.height * s)), Image.LANCZOS)
    l, t = (img.width - w) // 2, max(0, (img.height - h) // 3)
    img = img.crop((l, t, l + w, t + h))
    out = rounded(w + border * 2, h + border * 2, radius + border, fill=col(color or "lime") + (255,))
    mask = rounded(w, h, radius, fill=(255, 255, 255, 255)).split()[3]
    out.paste(img, (border, border), mask)
    sh = Image.new("RGBA", (out.width + 40, out.height + 40), (0, 0, 0, 0))
    m = Image.new("RGBA", out.size, (0, 0, 0, 150))
    m.putalpha(out.split()[3].point(lambda v: int(v * 0.55)))
    sh.alpha_composite(m, (20, 30))
    sh = sh.filter(ImageFilter.GaussianBlur(12))
    sh.alpha_composite(out, (20, 14))
    return sh


def _object_img(images, key, size, icon="package", color="lime"):
    """Vật thể đã cắt nền (ưu tiên) -> ảnh thường (khung) -> khối icon."""
    if key and images.get(str(key) + "__cut") and Path(images[str(key) + "__cut"]).exists():
        return prop_sprite(images, key, size, icon, color)
    p = images.get(key) if key else None
    if p and Path(p).exists():
        return _photo_card(p, int(size * 0.92), int(size * 0.66))
    return prop_fallback(icon, int(size * 0.75), color)


class Timeline(El):
    """Dòng thời gian dọc: trục cam mọc dần, mỗi mốc 'NĂM /' + tiêu đề + ghi chú (+ ảnh nhỏ)."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        items = [it if isinstance(it, dict) else {"title": str(it)} for it in (spec.get("items") or [])][:4]
        n = max(1, len(items))
        self.lx = 150
        blocks = []
        for it in items:
            parts = []
            yr = str(it.get("year") or it.get("label") or "").strip()
            if yr:
                parts.append(text_sprite(f"[g]{yr}[/g] /", 84, "black", "white", 800, align="left").a)
            if it.get("title"):
                parts.append(text_sprite(it["title"], 54, "xb", "white", 800, align="left", upper=True).a)
            if it.get("note"):
                parts.append(text_sprite(it["note"], 38, "semi_i", (175, 175, 175), 780, align="left", shadow=False).a)
            p = beat.images.get(it.get("img")) if it.get("img") else None
            if p and Path(p).exists() and n <= 3:
                try:
                    parts.append(_np(_photo_card(p, 620, 340)))
                except Exception:
                    pass
            hh = sum(x.shape[0] for x in parts) + 4 * len(parts)
            blk = np.zeros((max(hh, 10), 880, 4), np.uint8)
            y = 0
            for x in parts:
                isphoto = p is not None and x is parts[-1] and bool(it.get("img"))
                _alpha_over(blk, x[:, :880], 0 if isphoto else -14, y)
                y += x.shape[0] + 4
            blocks.append(blk)
        top, bot = 330, 1660
        total = sum(b.shape[0] for b in blocks) + 50 * (n - 1)
        self.sc = min(1.0, (bot - top) / max(total, 1))
        gap = ((bot - top) - total * self.sc) / max(1, n) if total * self.sc < (bot - top) else 50 * self.sc
        y = top + max(0, gap / 2)
        self.items = []
        for i, b in enumerate(blocks):
            cue = beat.when(items[i].get("cue") or {"auto": 0.06 + 0.78 * i / n}, 0.06 + 0.78 * i / n)
            self.items.append((y, b, cue))
            y += b.shape[0] * self.sc + max(gap, 50 * self.sc)
        self.y_end = y - max(gap, 50 * self.sc)

    def sfx(self):
        return [(c, "pop") for _, _, c in self.items]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf or not self.items:
            return
        acc = C["lime"]
        # trục: mọc tới mốc đang đọc
        reach = self.items[0][0]
        for y, b, c in self.items:
            if t >= c - 0.25:
                reach = y + 30
        if t >= self.items[-1][2] + 0.4:
            reach = self.y_end
        y0 = int(self.items[0][0] - 60)
        cv2.line(f, (self.lx, y0), (self.lx, int(self.y_end)), (70, 70, 72), 3, cv2.LINE_AA)
        cv2.line(f, (self.lx, y0), (self.lx, int(reach)), acc, 4, cv2.LINE_AA)
        for y, b, c in self.items:
            k = clamp((t - c) / 0.4)
            if k <= 0:
                cv2.circle(f, (self.lx, int(y + 30)), 9, (90, 90, 90), -1, cv2.LINE_AA)
                continue
            r = int(16 * e_back(clamp((t - c) / 0.3)))
            cv2.circle(f, (self.lx, int(y + 30)), r + 10, acc, 2, cv2.LINE_AA)
            cv2.circle(f, (self.lx, int(y + 30)), max(1, r), acc, -1, cv2.LINE_AA)
            ke = e_out(k)
            blit(f, b, self.lx + 50 + 60 * (1 - ke), y, self.sc, ke, anchor=(0, 0))


class StatBoxes(El):
    """Các ô số liệu nền cam chữ trắng + chú thích bên cạnh (kiểu '72,3 TỶ  | bữa ăn mỗi ngày')."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        rows = [r if isinstance(r, dict) else {"value": str(r)} for r in (spec.get("rows") or [])][:3]
        ink = spec.get("ink", "white")
        self.rows = []
        n = max(1, len(rows))
        for i, r in enumerate(rows):
            v = _np(_txt_img(str(r.get("value", "")), 76, "black", "white", 560, upper=True))
            lab = text_sprite(r.get("label", ""), 36, "semi", ink, 340, align="left", shadow=False).a if r.get("label") else None
            bw, bh = v.shape[1] + 36, v.shape[0] + 6
            box = np.zeros((bh, bw, 4), np.uint8)
            _alpha_over(box, _np(rounded(bw, bh, 10, fill=col("lime") + (255,))), 0, 0)
            _alpha_over(box, v, 18, 3)
            cue = beat.when(r.get("cue") or {"auto": 0.05 + 0.6 * i / n}, 0.05 + 0.6 * i / n)
            self.rows.append((box, lab, cue))

    def sfx(self):
        return [(c, "pop") for _, _, c in self.rows]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        y = self.y
        for box, lab, c in self.rows:
            k = clamp((t - c) / 0.35)
            if k > 0:
                a = box.copy()
                ww = max(1, int(a.shape[1] * e_out(k)))
                a[:, ww:, 3] = 0
                blit(f, a, self.x, y, 1.0, 1.0, anchor=(0, 0))
                if lab is not None:
                    kl = clamp((t - c - 0.2) / 0.35)
                    blit(f, lab, self.x + box.shape[1] + 18, y + box.shape[0] / 2, 1.0, kl, anchor=(0, 0.5))
            y += box.shape[0] + 34


class Disc(El):
    """Vật thể nổi trên đĩa tròn cam, dưới là trục ngang có chấm mốc + nhãn (năm)."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.obj = _np(_object_img(beat.images, spec.get("img"), int(spec.get("size", 560)),
                                   spec.get("icon", "package")))
        self.r = int(spec.get("r", 250))
        lc = "white" if spec.get("ink") == "white" else "#1c1c1e"
        self.lab = _np(_txt_img(spec.get("label", ""), 40, "black", lc, 500)) if spec.get("label") else None
        self.axis_y = int(spec.get("axis_y", self.y + self.r + 70))

    def sfx(self):
        return [(self.t0, "whoosh"), (self.t0 + 0.25, "pop")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        cx, cy = int(self.x), int(self.y)
        ka = e_out(clamp(pin / 0.7))
        ink = (60, 60, 60) if self.s.get("ink") != "white" else (200, 200, 200)
        cv2.line(f, (0, self.axis_y), (int(W * ka), self.axis_y), ink, 3, cv2.LINE_AA)
        kd = e_back(clamp(pin / 0.45), 1.4)
        if kd > 0:
            ov = f.copy()
            cv2.circle(ov, (cx, cy), max(1, int(self.r * kd)), col("lime"), -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.95, f, 0.05, 0, f)
        kd2 = clamp((pin - 0.35) / 0.3)
        if kd2 > 0:
            cv2.circle(f, (cx, self.axis_y), 14, col("lime"), -1, cv2.LINE_AA)
            cv2.circle(f, (cx, self.axis_y), 22, ink, 2, cv2.LINE_AA)
            if self.lab is not None:
                blit(f, self.lab, cx, self.axis_y + 55, 1.0, kd2)
        ko = e_back(clamp((pin - 0.15) / 0.5), 1.6)
        if ko > 0:
            bob = 6 * math.sin(t * 2.2)
            blit(f, self.obj, cx, cy - 20 + bob + 120 * (1 - ko), 0.7 + 0.3 * ko, clamp((pin - 0.15) / 0.15) * (1 - pout))


class Hub(El):
    """Sơ đồ toả nhánh: nút tròn trung tâm (vòng cam) nối xuống 2–4 mục (vật thể/icon + nhãn)."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        c = spec.get("center") or {}
        self.c_lab = _np(_txt_img(c.get("label", ""), 40, "black", "black", 200, upper=True)) if c.get("label") else None
        ic = icon_sprite(c.get("icon"), 120, "black") if c.get("icon") else None
        self.c_icon = _np(ic) if ic is not None else None
        items = [it if isinstance(it, dict) else {"label": str(it)} for it in (spec.get("items") or [])][:4]
        n = max(1, len(items))
        self.cy, self.iy = int(self.y), int(self.y + 560)
        xs = [W / 2] if n == 1 else [140 + (W - 280) * i / (n - 1) for i in range(n)]
        sz = 300 if n <= 2 else (240 if n == 3 else 200)
        self.items = []
        for i, it in enumerate(items):
            img = _np(_object_img(beat.images, it.get("img"), sz, it.get("icon", "package")))
            lab = _np(_txt_img(it.get("label", ""), 34 if n <= 3 else 30, "xb", "white", int(W / n) - 20)) if it.get("label") else None
            cue = beat.when(it.get("cue") or {"auto": 0.18 + 0.6 * i / n}, 0.18 + 0.6 * i / n)
            self.items.append((xs[i], img, lab, cue))

    def sfx(self):
        return [(self.t0, "pop")] + [(c, "swish") for *_, c in self.items]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        acc = col("lime")
        cx, cy, R = W // 2, self.cy, 120
        for x, img, lab, c in self.items:
            k = clamp((t - c + 0.3) / 0.45)
            if k <= 0:
                continue
            ty = self.iy - img.shape[0] / 2 - 10
            pts = []
            for j in range(25):
                u = j / 24 * e_io(k)
                p0, p3 = np.array([cx, cy + R]), np.array([x, ty])
                p1, p2 = np.array([cx, (cy + R + ty) / 2]), np.array([x, (cy + R + ty) / 2])
                q = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3
                pts.append(q)
            cv2.polylines(f, [np.int32(pts)], False, (230, 230, 230), 3, cv2.LINE_AA)
        kc = e_back(clamp(pin / 0.4), 1.5)
        if kc > 0:
            cv2.circle(f, (cx, cy), int(R * kc), (250, 250, 250), -1, cv2.LINE_AA)
            sweep = int(360 * clamp(pin / 0.9))
            cv2.ellipse(f, (cx, cy), (int((R + 16) * kc), int((R + 16) * kc)), -90, 0, sweep, acc, 8, cv2.LINE_AA)
            if self.c_icon is not None:
                blit(f, self.c_icon, cx, cy - (18 if self.c_lab is not None else 0), kc * 0.8, kc)
            if self.c_lab is not None:
                blit(f, self.c_lab, cx, cy + (48 if self.c_icon is not None else 0), kc * 0.9, kc)
        for x, img, lab, c in self.items:
            k = clamp((t - c) / 0.4)
            if k <= 0:
                continue
            blit(f, img, x, self.iy + 40 * (1 - e_out(k)), 0.6 + 0.4 * e_back(k, 1.4), clamp(k * 3) * (1 - pout))
            if lab is not None:
                blit(f, lab, x, self.iy + img.shape[0] / 2 + 30, 1.0, clamp((t - c - 0.2) / 0.3))


class LowerThird(El):
    """Chú thích góc dưới trái: thanh dọc cam + chữ trắng (kiểu lời dẫn của kênh)."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        self.spr = text_sprite(spec.get("text", ""), int(spec.get("size", 50)), "xb", "white", 760, align="left").a

    def sfx(self):
        return [(self.t0, "swish")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        h = self.spr.shape[0]
        kb = e_out(clamp(pin / 0.3))
        x, y = int(self.x), int(self.y)
        cv2.rectangle(f, (x, int(y + h * (1 - kb) / 2)), (x + 9, int(y + h - h * (1 - kb) / 2)), col("lime"), -1)
        k = e_out(clamp((pin - 0.12) / 0.45))
        blit(f, self.spr, x + 22 - 40 * (1 - k), y, 1.0, k * (1 - pout), anchor=(0, 0))


ELEMENTS.update({"timeline": Timeline, "statbox": StatBoxes, "disc": Disc, "hub": Hub, "lowerthird": LowerThird})
NQS_KINDS = ("timeline", "stat", "disc", "hub", "quote")


def expand_nqs(spec, s, E, T, title):
    kind = spec["kind"]
    if kind == "timeline":
        s["bg"] = _bg(spec)
        if title:
            T(title, 200, spec.get("size", 62), out="end", at=0.02)
        E.append({"type": "timeline", "items": spec.get("items") or [], "at": 0.0})
    elif kind == "stat":
        tone = spec.get("tone", "cream")
        s["bg"] = {"type": "paper", "tone": tone}
        ink = _ink(tone)
        y = 330
        if spec.get("heading"):
            T(str(spec["heading"]), 300, spec.get("size", 150), color=ink if ink == "white" else "#1c1c1e",
              anim="mask", upper=True, at=0.02, shadow=False)
            y = 470
        elif title:
            T(title, 290, 64, color="#1c1c1e" if ink != "white" else "white", anim="rise", at=0.02, shadow=False)
            y = 420
        E.append({"type": "statbox", "rows": spec.get("rows") or [], "x": 90, "y": y, "at": 0.0,
                  "ink": "#1c1c1e" if ink != "white" else "white"})
        if spec.get("img"):
            nr = len(spec.get("rows") or [])
            E.append({"type": "disc", "img": spec["img"], "x": 540, "y": max(1180, y + nr * 170 + 380), "r": 0,
                      "axis_y": 5000, "size": 620, "icon": spec.get("icon", "package"), **_cue({}, 1, 2, 0.25, 0.5)})
    elif kind == "disc":
        tone = spec.get("tone", "light")
        s["bg"] = {"type": "paper", "tone": tone}
        ink = _ink(tone)
        if title:
            T(title, 330, spec.get("size", 80), color="#1c1c1e" if ink != "white" else "white", anim="rise", at=0.02,
              shadow=False)
        E.append({"type": "disc", "img": spec.get("img"), "x": 540, "y": 900, "label": spec.get("label", ""),
                  "icon": spec.get("icon", "package"), "ink": "white" if ink == "white" else "black", "at": 0.05})
        if spec.get("note"):
            E.append({"type": "title", "text": spec["note"], "y": 1500, "size": 44, "font": "semi_i", "shadow": False,
                      "color": "#1c1c1e" if ink != "white" else "white", "anim": "rise", "max_w": 900,
                      **_cue({"cue": spec.get("note_cue")}, 1, 2, 0.4, 0.7)})
    elif kind == "hub":
        s["bg"] = _bg(spec)
        if title:
            T(title, 260, spec.get("size", 64), out="end", at=0.02)
        E.append({"type": "hub", "center": spec.get("center") or {}, "items": spec.get("items") or [],
                  "y": 620, "at": 0.02})
        if spec.get("note"):
            E.append({"type": "title", "text": spec["note"], "y": 1560, "size": 40, "font": "semi_i", "anim": "rise",
                      **_cue({}, 1, 2, 0.6, 0.8)})
    elif kind == "quote":
        s["bg"] = _bg(spec) if spec.get("bg_img") else {"type": "grid"}
        if s["bg"].get("type") == "image":
            s["bg"]["dim"] = spec.get("dim", 0.62)
        E.append({"type": "lowerthird", "text": spec.get("text") or re.sub(r"\[/?\w+\]", "", title or ""),
                  "x": 70, "y": 1180, "size": 52, "at": 0.08})



# ================================================================== HOOK BẢN ĐỒ (kiểu kênh mẫu)
def prop_fallback(icon="banknote", size=360, color="lime"):
    """Không có ảnh vật thể 3D: vẽ khối vuông nổi 3D có icon."""
    s = size
    img = Image.new("RGBA", (s + 60, s + 90), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = col(color)
    dark = tuple(int(v * 0.45) for v in c)
    for k in range(26, 0, -2):                                   # thành khối
        d.rounded_rectangle((30, 30 + k, 30 + s, 30 + s * 0.8 + k), 40, fill=dark + (255,))
    d.rounded_rectangle((30, 30, 30 + s, 30 + s * 0.8), 40, fill=c + (255,))
    ic = icon_sprite(icon, int(s * 0.42), "black")
    if ic is not None:
        im = ic if isinstance(ic, Image.Image) else Image.fromarray(getattr(ic, "a", ic))
        im = im.convert("RGBA")
        img.alpha_composite(im, (int(30 + s / 2 - im.width / 2), int(30 + s * 0.4 - im.height / 2)))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse((40, s * 0.8 + 50, s + 20, s * 0.8 + 86), fill=(0, 0, 0, 150))
    sh = sh.filter(ImageFilter.GaussianBlur(10))
    sh.alpha_composite(img)
    return sh


def prop_sprite(images, key, size, icon="banknote", color="lime"):
    p = images.get(str(key) + "__cut") if key else None
    p = p if p and Path(p).exists() else None
    if p:
        im = Image.open(p).convert("RGBA")
        sc = size / max(im.width, im.height)
        im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)
        a = np.array(im.split()[3])                              # bóng đổ mềm cho nổi khối
        sh = np.zeros((im.height + 60, im.width + 60), np.uint8)
        sh[40:40 + im.height, 34:34 + im.width] = a
        sh = cv2.GaussianBlur(sh, (0, 0), 12)
        out = np.zeros((im.height + 60, im.width + 60, 4), np.uint8)
        out[..., 3] = (sh * 0.55).astype(np.uint8)
        o = Image.fromarray(out)
        o.alpha_composite(im, (30, 20))
        return o
    return prop_fallback(icon, int(size * 0.8), color)


class MapProp(MapEl):
    """Vật thể 3D trên bản đồ: bật ra giữa màn hình, rồi bay về đúng toạ độ và thu nhỏ thành điểm mốc."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        im = prop_sprite(beat.images, spec.get("img"), int(spec.get("size", 420)), spec.get("icon", "banknote"),
                         spec.get("color", "lime"))
        self.spr = Sprite(pil_to_np(im))
        self.lab = tag_sprite(spec["label"], 38, spec.get("color", "lime")) if spec.get("label") else None
        self.badge = None
        if spec.get("badge"):
            b = Image.new("RGBA", (150, 150), (0, 0, 0, 0))
            ImageDraw.Draw(b).ellipse((6, 6, 144, 144), fill=col(spec.get("badge_color", "red")) + (235,))
            t_ = text_sprite(str(spec["badge"]), size=58, kind="black", color="white").a
            b.alpha_composite(Image.fromarray(t_), (75 - t_.shape[1] // 2, 75 - t_.shape[0] // 2))
            self.badge = pil_to_np(b)
        self.fly = beat.when(spec["fly_at"], spec.get("_fly_auto")) if spec.get("fly_at") is not None else None
        self.fs = float(spec.get("fly_scale", 0.42))

    def sfx(self):
        out = [(self.t0, "pop")]
        if self.fly is not None:
            out.append((self.fly, "whoosh"))
        if self.badge is not None:
            out.append((self.t0 + 0.55, "stamp"))
        return out

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        ax, ay, z = self.lonlat(t) if "lon" in self.s else (self.x, self.y, 1)
        k = e_back(clamp(pin / 0.45), 1.6)
        if self.fly is not None:                              # bắt đầu giữa màn hình -> bay về điểm
            sx0, sy0 = float(self.s.get("x0", W / 2)), float(self.s.get("y0", 820))
            u = e_io(clamp((t - self.fly) / 0.9))
            x, y = lerp(sx0, ax, u), lerp(sy0, ay - 40 * u, u)
            sc = lerp(1.0, self.fs, u)
        else:
            x, y, sc = ax, ay - 60, float(self.s.get("scale", 1.0))
        if not (-400 < x < W + 400 and -400 < y < H + 400):
            return
        bob = 6 * math.sin(t * 2.2)
        blit(f, self.spr.a, x, y + bob, sc * k, clamp(pin / 0.12) * (1 - pout), spr=self.spr)
        hh = self.spr.a.shape[0] * sc * k
        if self.lab is not None and pin > 0.25:
            blit(f, self.lab.a, x, y + bob + hh * 0.5 + 26, 1.0, clamp((pin - 0.25) / 0.3) * (1 - pout))
        if self.badge is not None and pin > 0.55:
            kb = e_back(clamp((pin - 0.55) / 0.35), 2.2)
            ww = self.spr.a.shape[1] * sc * k
            blit(f, self.badge, x - ww * 0.36, y + bob - hh * 0.32, 0.8 * kb, 1 - pout)


class MapLine(MapEl):
    """Đường dẫn nét đứt có màu chạy từ A tới B trên bản đồ."""

    def sfx(self):
        return [(self.t0, "whoosh")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        bg = self.beat.bg
        if not isinstance(bg, MapBG):
            return
        p = e_io(clamp(pin / float(self.s.get("dur", 0.9))))
        a, b = self.s["a"], self.s["b"]
        n = 60
        pts = []
        for u in np.linspace(0, p, max(2, int(n * p))):
            lo, la = lerp(a[0], b[0], u), lerp(a[1], b[1], u)
            x, y, _ = bg.xy(lo, la, t)
            bend = math.sin(math.pi * u) * float(self.s.get("bend", 60))
            pts.append((x, y - bend))
        c = col(self.s.get("color", "lime"))
        al = 1 - pout
        ov = f.copy()
        for i in range(0, len(pts) - 1):
            if i % 3 == 2:
                continue
            cv2.line(ov, (int(pts[i][0]), int(pts[i][1])), (int(pts[i + 1][0]), int(pts[i + 1][1])), c, 7, cv2.LINE_AA)
        if p < 1 and pts:
            cv2.circle(ov, (int(pts[-1][0]), int(pts[-1][1])), 12, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(ov, al, f, 1 - al, 0, f)


class MapFrame(MapEl):
    """Khung viền tự vẽ quanh một vùng trên bản đồ (chốt ý)."""

    def sfx(self):
        return [(self.t0, "pop")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        bg = self.beat.bg
        if not isinstance(bg, MapBG):
            return
        xs, ys = [], []
        for lo, la in self.s["pts"]:
            x, y, _ = bg.xy(lo, la, t)
            xs.append(x)
            ys.append(y)
        pad = float(self.s.get("pad", 150))
        x0, x1 = max(40, min(xs) - pad), min(W - 40, max(xs) + pad)
        y0, y1 = max(380, min(ys) - pad - 60), min(H - 420, max(ys) + pad)
        if x1 - x0 < 300:
            cxm = (x0 + x1) / 2
            x0, x1 = cxm - 150, cxm + 150
        per = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        L = 2 * ((x1 - x0) + (y1 - y0))
        left = L * e_io(clamp(pin / 0.7))
        c = col(self.s.get("color", "lime"))
        for i in range(4):
            (ax_, ay_), (bx_, by_) = per[i], per[i + 1]
            seg = math.hypot(bx_ - ax_, by_ - ay_)
            if left <= 0:
                break
            u = min(1.0, left / seg)
            cv2.line(f, (int(ax_), int(ay_)), (int(lerp(ax_, bx_, u)), int(lerp(ay_, by_, u))), c, 5, cv2.LINE_AA)
            left -= seg


class Tilt(El):
    """Nghiêng phối cảnh 3D khi camera lao xuống (giả lập camera 3D của After Effects)."""

    def sfx(self):
        return []

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, _ = lf
        d = float(self.s.get("dur", 1.1))
        if pin > d:
            return
        k = math.sin(math.pi * pin / d) * float(self.s.get("amount", 0.16))
        if k < 0.01:
            return
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = np.float32([[W * k, H * k * 0.35], [W * (1 - k), H * k * 0.35], [W * (1 + k * 0.4), H], [-W * k * 0.4, H]])
        M = cv2.getPerspectiveTransform(src, dst)
        f[:] = cv2.warpPerspective(f, M, (W, H), borderMode=cv2.BORDER_REPLICATE)


ELEMENTS.update({"mapprop": MapProp, "mapline": MapLine, "mapframe": MapFrame, "tilt": Tilt})


class HeroSticker(El):
    """Nhân vật/vật thể chính kiểu kênh mẫu: TO, ở giữa màn hình, viền trắng sticker; bản đồ lao xuống phía sau."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        size = int(spec.get("size", 560))
        key = spec.get("img")
        cut = beat.images.get(str(key) + "__cut") if key else None
        if cut and Path(cut).exists():
            im = _sticker(cut, size, gray=False, stroke=12)
        else:
            im = prop_fallback(spec.get("icon", "banknote"), int(size * 0.75), spec.get("color", "lime"))
        self.spr = Sprite(pil_to_np(im))
        self.top = text_sprite(spec["top"], size=60, kind="black", color="white", shadow=True) if spec.get("top") else None
        self.badge = None
        if spec.get("badge"):
            txt = str(spec["badge"]).upper()[:12]
            t_ = text_sprite(txt, size=60 if len(txt) <= 3 else 46, kind="black", color="white").a
            bw = max(170, t_.shape[1] + 70)                # chữ dài -> huy hiệu dạng viên thuốc, không bị cắt
            b = Image.new("RGBA", (bw, 170), (0, 0, 0, 0))
            d_ = ImageDraw.Draw(b)
            if bw == 170:
                d_.ellipse((6, 6, 164, 164), fill=col(spec.get("badge_color", "red")) + (240,))
            else:
                d_.rounded_rectangle((6, 40, bw - 6, 130), 45, fill=col(spec.get("badge_color", "red")) + (240,))
            b.alpha_composite(Image.fromarray(t_), (bw // 2 - t_.shape[1] // 2, 85 - t_.shape[0] // 2))
            self.badge = pil_to_np(b)
        self.keys = []                                # [(t, x, y, scale, thời_lượng)]
        ka = spec.get("keys_auto")
        if ka:
            kx = float(ka[3]) if len(ka) > 3 and ka[3] is not None else W / 2
            self.keys = [(beat.when({"auto": ka[0]}), kx, float(ka[1]), float(ka[2]), 0.6)]
        self.top_at = beat.when(spec["top_at"], 0.4) if spec.get("top_at") is not None else None

    def sfx(self):
        out = [(self.t0, "pop")]
        if self.badge is not None:
            out.append((self.t0 + 0.6, "stamp"))
        return out

    def pose(self, t):
        x, y, sc = float(self.s.get("x", W / 2)), float(self.s.get("y", 860)), 1.0
        for (tk, kx, ky, ks, dur) in self.keys:
            u = e_io(clamp((t - tk) / dur))
            if u <= 0:
                break
            x, y, sc = lerp(x, kx, u), lerp(y, ky, u), lerp(sc, ks, u)
        return x, y, sc

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        x, y, sc = self.pose(t)
        k = e_back(clamp(pin / 0.45), 1.7)
        bob = 5 * math.sin(t * 2.0)
        blit(f, self.spr.a, x, y + bob, sc * k, clamp(pin / 0.1) * (1 - pout), spr=self.spr)
        hh, ww = self.spr.a.shape[0] * sc * k, self.spr.a.shape[1] * sc * k
        if self.top is not None and self.top_at is not None and t >= self.top_at:
            a = clamp((t - self.top_at) / 0.3)
            blit(f, self.top.a, x, y - hh * 0.5 - 38 + 20 * (1 - a), 1.0, a * (1 - pout), spr=self.top)
        if self.badge is not None and pin > 0.6:
            kb = e_back(clamp((pin - 0.6) / 0.35), 2.2)
            blit(f, self.badge, x - ww * 0.38, y - hh * 0.3, 0.85 * kb, 1 - pout)


ELEMENTS.update({"hero": HeroSticker})


class MapRing(MapEl):
    """Viền khu vực phát sáng quanh nơi xảy ra: tự vẽ dần, tô mờ bên trong, nhấp nháy nhẹ (kiểu viền quận/tỉnh)."""

    def __init__(self, spec, beat):
        super().__init__(spec, beat)
        rng = np.random.default_rng(sum(ord(ch) * (i + 1) for i, ch in enumerate(str(spec.get("seed", "x")))) % (2 ** 31))
        n = 64
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        noise = np.zeros(n)
        for k, amp in ((2, 0.10), (3, 0.08), (5, 0.06), (9, 0.035)):
            noise += amp * np.sin(k * ang + rng.uniform(0, 6.28))
        self.shape = np.stack([np.cos(ang) * (1 + noise), np.sin(ang) * (1 + noise) * 1.08], -1)
        self.r = float(spec.get("r", 0.3))

    def sfx(self):
        return [(self.t0, "swish")]

    def draw(self, f, t, cam):
        lf = self.life(t)
        if not lf:
            return
        pin, pout = lf
        cx, cy, _ = self.lonlat(t)
        bg = self.beat.bg
        if not isinstance(bg, MapBG):
            return
        ex, ey, _ = bg.xy(self.s["lon"], self.s["lat"] + self.r, t)
        R = math.hypot(ex - cx, ey - cy)
        if R < 18 or R > W * 1.6:
            return
        fade = clamp((W * 1.6 - R) / (W * 0.5)) * (1 - pout)
        pts = (self.shape * R + np.array([cx, cy])).astype(np.float32)
        prog = e_io(clamp(pin / 0.9))
        m = max(2, int(len(pts) * prog))
        part = (pts[:m] * 4).astype(np.int32)
        acc = C["lime"]
        if prog >= 1:
            ov = f.copy()
            cv2.fillPoly(ov, [(pts * 4).astype(np.int32)], acc, cv2.LINE_AA, shift=2)
            cv2.addWeighted(ov, 0.10 * fade, f, 1 - 0.10 * fade, 0, f)
        glow = np.zeros((H // 4, W // 4, 3), np.uint8)
        cv2.polylines(glow, [part // 4], prog >= 1, acc, 4, cv2.LINE_AA, shift=2)
        glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 3), (W, H), interpolation=cv2.INTER_LINEAR)
        puls = 0.75 + 0.25 * math.sin(t * 5)
        cv2.addWeighted(f, 1.0, glow, 0.9 * fade * puls, 0, f)
        ov = f.copy()
        cv2.polylines(ov, [part], prog >= 1, acc, 4, cv2.LINE_AA, shift=2)
        cv2.addWeighted(ov, fade, f, 1 - fade, 0, f)


ELEMENTS.update({"mapring": MapRing})


def expand_maphook(spec, s, E, T, title, _cue):
    """Hook bản đồ kiểu kênh mẫu (Tình Báo Thị Trường / Người Quan Sát):
    câu mở + đường biên tự vẽ -> nhân vật/vật thể TO giữa màn hình + con số chữ lớn -> bản đồ lao xuống nơi xảy ra
    phía sau -> đối tượng thứ hai xếp dưới (huy hiệu so sánh) hoặc hàng chục ghim đỏ."""
    def P(v):
        if isinstance(v, dict) and num(v.get("lon")) is not None and num(v.get("lat")) is not None:
            return dict(v, lon=num(v["lon"]), lat=num(v["lat"]))
        return None
    place = P(fix_place(spec.get("place"))) or P(spec.get("to")) or {"name": "Hà Nội", "lon": 105.85, "lat": 21.03}
    hook = spec.get("hook") if isinstance(spec.get("hook"), dict) else {}
    marks = [m for m in (P(m) for m in (spec.get("markers") or [])[:2]) if m]
    pins = spec.get("pins") if isinstance(spec.get("pins"), dict) else None
    in_vn = 101.5 <= lon360(place["lon"]) <= 110.5 and 8.0 <= place["lat"] <= 24.0
    hl = spec.get("highlight") or (["VNM"] if in_vn else [])
    wide = {"lon": place["lon"], "lat": place["lat"] + (1.2 if in_vn else 2.0), "z": 13.0 if in_vn else 8.0}
    z_city = float(spec.get("z_end", 900))
    crash = {"auto": 0.28}
    s["bg"] = {"type": "map", "highlight": hl, "rot": spec.get("rot", [-4.0, -1.0]), "flag_fill": True,
               "outline_at": {"auto": 0.01}, "camera": [
                   {"at": 0, "lon": wide["lon"], "lat": wide["lat"], "z": wide["z"]},
                   {"at": crash, "_auto": 0.28, "lon": place["lon"], "lat": place["lat"], "z": 70, "move": 0.75},
                   {"at": {"auto": 0.45}, "_auto": 0.45, "lon": place["lon"], "lat": place["lat"], "z": z_city * 0.45,
                    "move": 1.0},
                   {"at": {"auto": 0.8}, "_auto": 0.8, "lon": place["lon"], "lat": place["lat"], "z": z_city, "move": 1.4}]}
    s["min_dur"] = 4.5
    E.append({"type": "tilt", "at": crash, "_auto": 0.28, "dur": 1.2, "amount": 0.14})
    intro = str(hook.get("intro") or "").strip()
    if intro:                                         # "HÃY TƯỞNG TƯỢNG" / "THÁNG 7/2025"
        E.append({"type": "title", "text": intro if "[" in intro else "[g]" + intro + "[/g]", "y": 860, "size": 112, "at": 0.0, "out": {"auto": 0.16},
                  "_out_auto": 0.16, "out_dur": 0.2})
    hero_at = {"auto": 0.17} if intro else 0.0                 # vật thể có mặt ngay khung hình đầu tiên
    second = bool(marks)
    keys = []
    if second:                                        # có đối tượng thứ hai: nhân vật chính lùi lên trên
        keys = [(None, W / 2, 640, 0.72, 0.6)]
    # kiểu Người Quan Sát: vật thể 3D bật ra ngay giữa màn hình, con số chữ trắng ngay dưới;
    # khi đối tượng chính xuất hiện, vật thể thu nhỏ bay lên góc trên trái và ở lại làm "chú thích"
    E.append({"type": "hero", "img": hook.get("img"), "icon": hook.get("icon", "banknote"), "size": 600,
              "x": W / 2, "y": 860, "at": hero_at, "_auto": 0.17 if intro else 0.0,
              "top": "" if second else place.get("name", ""), "top_at": {"auto": 0.5},
              "keys_auto": [0.42, 300, 0.4, 190] if second else None, "color": hook.get("color", "lime")})
    if hook.get("value"):
        E.append({"type": "title", "text": str(hook["value"]), "y": 1250, "size": 96, "cps": 60,
                  "at": {"auto": 0.22} if intro else 0.18, "out": {"auto": 0.42} if second else "end", "out_dur": 0.2})
    if hook.get("label"):
        E.append({"type": "title", "text": "[g]" + str(hook["label"]) + "[/g]", "y": 1360, "size": 48, "anim": "rise",
                  "at": {"auto": 0.28} if intro else 0.45, "out": {"auto": 0.42} if second else "end", "out_dur": 0.2})
    E.append({"type": "mapring", "lon": place["lon"], "lat": place["lat"], "r": float(spec.get("ring_r", 0.3)),
              "seed": place.get("name", ""), "at": {"auto": 0.34}, "_auto": 0.34})
    for i, m in enumerate(marks):
        at = 0.46 + 0.2 * i
        main = i == 0                                  # đối tượng chính: TO giữa màn hình, tên địa điểm phía trên
        x, y = W / 2, (880 if main else 1420)
        E.append({"type": "hero", "img": m.get("img"), "icon": m.get("icon", "map-pin"), "size": 540 if main else 380,
                  "x": x, "y": y, "at": {"auto": at}, "_auto": at, "badge": m.get("badge"),
                  "top": place.get("name", "") if main else "", "top_at": {"auto": at + 0.04},
                  "color": m.get("color", "lime" if main else "red")})
        if m.get("name"):
            E.append({"type": "title", "text": "[g]" + str(m["name"]) + "[/g]" if main else str(m["name"]),
                      "y": y + (300 if main else 230), "size": 50 if main else 42, "x": x,
                      "at": {"auto": at + 0.05}, "_auto": at + 0.05})
    if pins:
        E.append({"type": "cluster", "lon": place["lon"], "lat": place["lat"], "n": int(num(pins.get("n")) or 30),
                  "spread": num(pins.get("spread")) or 0.08, "label": "", "color": "red",
                  "at": {"auto": 0.5}, "_auto": 0.5})
        if pins.get("label"):
            E.append({"type": "title", "text": str(pins["label"]), "y": 1560, "size": 70, "at": {"auto": 0.6},
                      "_auto": 0.6})
    cap = spec.get("caption")
    if cap and not marks and not pins:
        E.append({"type": "title", "text": cap, "y": 1580, "size": 64, "at": {"auto": 0.7}, "_auto": 0.7})


# ------------------------------------------------------------------ dựng
def make_beats(story, infos, images, ai_keys, work):
    beats, t = [], 0.0
    specs = [dict(b) for b in story["beats"]]
    used = {}
    for sp in specs:                         # một ảnh nền dùng tối đa 2 lần, tránh lặp hình
        if sp.get("bg_img") and sp["bg_img"] not in images:
            sp.pop("bg_img", None)           # ảnh nền không tải được -> nền lưới, không ô màu trống
        if sp.get("kind") == "photos":       # bỏ ảnh thiếu để bố cục tự căn lại
            sp["photos"] = [p for p in (sp.get("photos") or []) if isinstance(p, dict) and p.get("img") in images]
        k = sp.get("bg_img")
        if k:
            used[k] = used.get(k, 0) + 1
            if used[k] > 2:
                sp.pop("bg_img", None)
    for i in range(1, len(specs)):          # các beat bảng liền nhau: camera lướt liên tục, không chuyển cảnh
        if specs[i].get("kind") == "board" and specs[i - 1].get("kind") == "board":
            specs[i]["enter"] = "board"
    for i, sp in enumerate(specs):                # mở chương mới -> cháy phim ánh cam
        if i > 0 and sp.get("chapter") and sp.get("enter") != "board":
            sp["enter"] = "burn"
    for i, sp in enumerate(specs):
        nxt = specs[i + 1].get("enter", "whip") if i + 1 < len(specs) else "none"
        b = Beat(i, sp, infos[i]["words"], infos[i]["speech"], images, work, ai_keys, TR.get(nxt, 0.5))
        b.start = t
        t += b.dur
        beats.append(b)
    i = 0
    while i < len(beats):                   # gom chuỗi beat bảng -> 1 tấm bảng chung
        if beats[i].kind == "board":
            j = i
            while j + 1 < len(beats) and beats[j + 1].kind == "board":
                j += 1
            try:
                bd = Board(beats[i:j + 1], images)
                for b in beats[i:j + 1]:
                    b.board = bd
            except Exception as e:
                import traceback
                traceback.print_exc()
                print("  ! bảng sơ đồ lỗi:", e)
            i = j + 1
        else:
            i += 1
    return beats, t


def compose(beats, T, total):
    i = 0
    while i + 1 < len(beats) and beats[i + 1].start <= T:
        i += 1
    return post(_compose(beats, T, total), beats, i, T, total)


def _compose(beats, T, total):
    i = 0
    while i + 1 < len(beats) and beats[i + 1].start <= T:
        i += 1
    b = beats[i]
    if i + 1 < len(beats):
        nb = beats[i + 1]
        tr = TR.get(nb.enter, 0.5)
        if tr and T >= nb.start - tr / 2:
            k = (T - (nb.start - tr / 2)) / tr
            return transition(nb.enter, b.frame(T - b.start), nb.frame(max(0.0, T - nb.start)), k)
    if i > 0:
        tr = TR.get(b.enter, 0.5)
        if tr and T < b.start + tr / 2:
            pb = beats[i - 1]
            k = (T - (b.start - tr / 2)) / tr
            return transition(b.enter, pb.frame(T - pb.start), b.frame(max(0.0, T - b.start)), k)
    f = b.frame(T - b.start)
    if total - T < 0.5:
        f = cv2.convertScaleAbs(f, alpha=max(0.0, (total - T) / 0.5))
    return f


def render_chunk(args):
    story, infos, images, ai_keys, work, f0, f1, part = args
    apply_theme(THEME_ID)
    OV.update(story.get("_ov", {}))
    beats, total = make_beats(story, infos, images, ai_keys, work)
    tmp, out = work / f"part{part:02d}.tmp.mp4", work / f"part{part:02d}.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                          "-pix_fmt", "yuv420p", "-r", str(FPS), str(tmp)], stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        p.stdin.write(compose(beats, fi / FPS, total).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg lỗi ở phần {part}")
    tmp.rename(out)
    return part


def prepare(story, work, images, use_tts=True):
    """Lồng tiếng từng beat -> thời lượng + mốc thời gian từng chữ."""
    voice = story.get("voice") or os.getenv("TTS_VOICE") or "vi-VN-HoaiMyNeural"
    rate = story.get("rate") or "+12%"
    vv_voice = os.getenv("VIVIBE_VOICE_ID") or story.get("vivibe_voice") or "24oEtXGic7NhDjXzmDbDvt"  # Quang Anh
    vv_speed = float(os.getenv("VIVIBE_SPEED") or story.get("vivibe_speed") or 1.1)
    vv_files = {}
    if use_tts and os.getenv("VIVIBE_API_KEY"):
        from concurrent.futures import ThreadPoolExecutor

        def job(i):
            f = work / f"vv{i:02d}.audio"
            return i, (f if vivibe_tts(story["beats"][i]["narration"], f, vv_voice, vv_speed) else None)
        with ThreadPoolExecutor(max_workers=1) as ex:          # tuần tự: Vivibe chỉ xử lý 1 job/lần
            vv_files = dict(ex.map(job, range(len(story["beats"]))))
        for i in [k for k, v in vv_files.items() if not v]:    # thử lại đoạn lỗi
            vv_files[i] = job(i)[1]
        ok = sum(1 for v in vv_files.values() if v)
        print("Giọng Vivibe:", ok, "/", len(story["beats"]), "đoạn")
        if ok < len(story["beats"]):                          # không trộn 2 giọng trong 1 video
            print("Vivibe thiếu đoạn -> dùng giọng dự phòng cho cả video")
            vv_files = {}
    infos = []
    for i, b in enumerate(story["beats"]):
        exact = False                               # mốc chữ thật từ edge-tts -> không cắt khoảng lặng đầu
        if use_tts and vv_files.get(i):
            pcm = mp3_to_pcm(vv_files[i])
            words = []                              # Vivibe không trả mốc từng chữ -> chia theo độ dài
        elif use_tts:
            mp3 = work / f"v{i:02d}.mp3"
            words = tts_words(b["narration"], mp3, voice, rate)
            pcm = mp3_to_pcm(mp3)
            words = [w for w in words if w[2]]
            exact = len(words) >= 2
        if use_tts:
            if len(words) < 2:
                toks = b["narration"].split()
                tot = sum(len(x) + 1 for x in toks)
                acc, dur, words = 0, len(pcm) / SR, []
                for tk in toks:
                    words.append((dur * acc / tot, dur * len(tk) / tot, tk))
                    acc += len(tk) + 1
        else:
            pcm, words = fake_speech(b["narration"])
        nz = np.nonzero(np.abs(pcm) > 0.01)[0]
        if len(nz) and nz[0] > int(0.15 * SR) and not exact:   # bỏ khoảng lặng đầu (giọng Vivibe)
            cut = nz[0] - int(0.05 * SR)
            pcm, nz = pcm[cut:], nz - cut
        speech = (nz[-1] + 1) / SR if len(nz) else len(pcm) / SR
        infos.append({"pcm": pcm[:int(speech * SR) + 1], "words": words, "speech": speech})
        print(f"Beat {i + 1}: {speech:.1f}s – {b['narration'][:50]}")
    return infos


def build(story, work, images, out_path, use_tts=True, workers=2, ai_keys=()):
    ensure_fonts()
    apply_theme(THEME_ID)   # 6 = kiểu "Người Quan Sát" (cam), 1 = "Tình Báo" (xanh chanh)
    story = ensure_map_intro(trim_story(story))
    import datetime as _dt
    OV.update(channel=story.get("channel_name") or "Quyền Xây Dòng Tiền", series=story.get("series") or "",
              date=(_dt.datetime.utcnow() + _dt.timedelta(hours=7)).strftime("%d.%m.%Y"))
    story = theme_story(story)
    story["_ov"] = dict(OV)
    if any((b.get("kind") == "map" or (b.get("bg") or {}).get("type") == "map") for b in story["beats"]):
        load_map()
        build_satellite(story)
        try:
            fetch_detail(story)
        except Exception as e:
            print("Bỏ qua ảnh vệ tinh nét cao:", e)
    if any(b.get("kind") == "globe" for b in story["beats"]):
        load_map()
        globe_texture()
    work = Path(work)
    infos = prepare(story, work, images, use_tts)
    lite = [{"words": x["words"], "speech": x["speech"]} for x in infos]
    beats, total = make_beats(story, lite, images, ai_keys, work)
    nfr = int(round(total * FPS))
    cuts = [int(nfr * k / workers) for k in range(workers + 1)]
    jobs = [(story, lite, images, list(ai_keys), work, cuts[k], cuts[k + 1], k) for k in range(workers)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            pool.map(render_chunk, jobs)
    else:
        for j in jobs:
            render_chunk(j)
    (work / "parts.txt").write_text("".join(f"file 'part{k:02d}.mp4'\n" for k in range(workers)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "parts.txt",
                    "-c", "copy", "video_only.mp4"], cwd=work, check=True)
    # âm thanh
    n = int(total * SR) + SR
    voice = np.zeros(n, np.float32)
    fx = np.zeros(n, np.float32)
    cache = {}

    def put(buf, kind, t, gain=1.0):
        w = cache.setdefault(kind, synth(kind)) * gain
        s0 = max(0, int(t * SR))
        if s0 < n:
            buf[s0:s0 + len(w)] += w[:n - s0]

    for b, info in zip(beats, infos):
        st = int((b.start + LEAD) * SR)
        v = info["pcm"]
        voice[st:st + len(v)] += v[:max(0, n - st)]
        if b.i > 0 and b.enter in ("whip", "whip_up", "zoom", "fade", "push", "push_up", "wipe", "spin", "slices",
                                    "iris", "burn"):
            put(fx, "whoosh", b.start - 0.28, 0.4 if b.enter in ("fade", "burn") else 0.9)
        if b.enter == "board":
            put(fx, "swish", b.start - 0.12, 1.4)
        if b.enter == "glitch":
            put(fx, "swish", b.start - 0.15, 1.6)
            put(fx, "alert", b.start - 0.05, 0.35)
        if b.enter == "flash":
            put(fx, "stamp", b.start - 0.05, 0.5)
        for tt, kind in b.sfx():
            if kind and tt < b.dur:
                put(fx, kind, b.start + tt)
    voice = voice / (np.max(np.abs(voice)) or 1) * 0.89
    music = music_bed(total + 1, THEME.get("bpm", 100))[:n]
    env = np.convolve(np.abs(voice), np.ones(4410) / 4410, "same")
    mix = voice + 0.55 * fx + music * (0.75 - 0.4 * np.clip(env * 12, 0, 1))
    mix = np.tanh(mix * 1.1) * 0.95
    write_wav(work / "mix.wav", mix[:int(total * SR)])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "video_only.mp4", "-i", "mix.wav", "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
                    str(out_path)], cwd=work, check=True)
    return out_path


def collect_images(story, work, gen=None, pexels=None):
    """story['images'][key] = 'prompt AI' | {'pexels': 'từ khoá', 'ai': 'prompt'} | {'url': 'https://...'}
    Trả về (paths, ai_keys) — ai_keys: ảnh do AI tạo (gắn nhãn 'Ảnh minh họa')."""
    items = story.get("images", {})
    paths, ai_keys = {}, set()
    if gen is None and pexels is None:
        for i, k in enumerate(items):
            p = Path(work) / f"img_{k}.png"
            placeholder_image(p, k, i)
            paths[k] = p
            ai_keys.add(k)
        return paths, ai_keys
    from concurrent.futures import ThreadPoolExecutor

    def job(kv):
        k, spec = kv
        p = Path(work) / f"img_{k}.jpg"
        if isinstance(spec, str):
            spec = {"ai": spec}
        if spec.get("url"):
            try:
                import requests
                r = requests.get(spec["url"], timeout=60)
                if r.ok and len(r.content) > 2000:
                    p.write_bytes(r.content)
                    Image.open(p).verify()
                    return k, p, "url"
            except Exception as e:
                print("Ảnh URL lỗi:", k, e)
        if spec.get("pexels") and pexels:
            try:
                ok = pexels(spec["pexels"], p, desc=spec.get("ai") or spec["pexels"])
            except TypeError:
                ok = pexels(spec["pexels"], p)
            if ok:
                return k, p, "pexels"
        if spec.get("ai") and gen and gen(spec["ai"], p):
            return k, p, "ai"
        kw = spec.get("pexels") or spec.get("fallback") or (None if str(k).startswith("_prop") else str(spec.get("ai") or "")[:60])
        if kw and pexels:                    # AI vẽ lỗi: lấy ảnh kho gần đúng nhất
            isprop = str(k).startswith("_prop")
            try:
                if isprop:                   # vật thể hook: bắt buộc qua AI thị giác, không đạt thì dùng khối icon
                    desc = ("ONE single clearly visible object on a plain or simple background, no people, no text: "
                            + str(spec.get("fallback") or kw))
                    if pexels(kw, p, desc=desc) or pexels(kw.replace(" isolated", ""), p, desc=desc):
                        return k, p, "pexels"
                elif pexels(kw, p, desc=spec.get("ai") or kw, force=True):
                    return k, p, "pexels"
            except Exception as e:
                print("Ảnh kho dự phòng lỗi:", k, e)
        return k, None, None
    with ThreadPoolExecutor(max_workers=3) as ex:
        for k, p, src in ex.map(job, items.items()):
            if p:
                paths[k] = p
                if src == "ai":
                    ai_keys.add(k)
    print("Ảnh:", {k: ("ai" if k in ai_keys else "thật") for k in paths}, "thiếu:", [k for k in items if k not in paths])
    return paths, ai_keys


# ------------------------------------------------------------------ chạy thử local
if __name__ == "__main__":
    story = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    story = story.get("script", story)
    work = Path(os.getenv("WORK", "/tmp/motion_work"))
    work.mkdir(parents=True, exist_ok=True)
    ensure_fonts()
    images, ai_keys = collect_images(story, work)
    if any(b.get("kind") == "map" for b in story["beats"]):
        load_map()
        build_satellite(story)
    if "--stills" in sys.argv:
        times = [float(x) for x in sys.argv[sys.argv.index("--stills") + 1].split(",")]
        infos = prepare(story, work, images, use_tts=False)
        beats, total = make_beats(story, infos, images, ai_keys, work)
        print(f"Tổng: {total:.1f}s; mốc beat:", " ".join(f"{b.start:.1f}" for b in beats))
        for T in times:
            f = compose(beats, T, total)
            out = work / f"still_{T:05.1f}.jpg"
            cv2.imwrite(str(out), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    elif "--render" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--render") + 1]).resolve()
        build(story, work, images, out, use_tts=False, ai_keys=ai_keys)
        print("Xong:", out)
