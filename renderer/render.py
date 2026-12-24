import time
"""
Render video tài chính tự động từ kịch bản trong Supabase.

Luồng: đọc bảng videos (VIDEO_ID) -> lồng tiếng tiếng Việt (edge-tts)
-> ảnh nền (Pexels, hoặc nền gradient nếu không có key) -> chữ tiêu đề
-> ghép từng cảnh bằng ffmpeg -> phụ đề -> upload Supabase Storage
-> cập nhật trạng thái -> gọi webhook n8n để đăng bài.

Chạy thử không cần Supabase:  python render.py --sample
"""
import asyncio
import glob
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ------------------------------------------------------------------ cấu hình
W, H, FPS = 1080, 1920, 30
VIDEO_ID = os.getenv("VIDEO_ID", "")
SB_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SB_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
PEXELS_KEY = os.getenv("PEXELS_API_KEY", "")
PIXABAY_KEY = os.getenv("PIXABAY_API_KEY", "")
USED_STOCK = set()   # nguồn ảnh thật đã dùng -> ghi nguồn vào mô tả video
WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")
THUMB_URL = ""
VOICE = os.getenv("TTS_VOICE") or "vi-VN-HoaiMyNeural"   # hoặc vi-VN-NamMinhNeural
RATE = os.getenv("TTS_RATE") or "+8%"
AI_BASE_URL = (os.getenv("AI_BASE_URL") or "http://160.30.112.155:8317/v1").rstrip("/")
AI_API_KEY = os.getenv("AI_API_KEY", "")
AI_IMAGE_MODELS = [m.strip() for m in (os.getenv("AI_IMAGE_MODELS") or "gpt-image-2.6,gpt-image-2.5,gpt-image-2,gemini-3.1-flash-image").split(",") if m.strip()]
IMG_STYLE = (", vertical 9:16 composition, photorealistic editorial photo, cinematic lighting, "
             "shallow depth of field, no text, no letters, no numbers, no watermark, no logos")
BRAND = os.getenv("BRAND_COLOR") or "#F5B700"          # màu mặc định nếu mẫu không có
HERE = Path(__file__).resolve().parent
MUSIC = HERE / "assets" / "music.mp3"                     # tuỳ chọn
SAMPLE_MODE = "--sample" in sys.argv


def find_font(bold=True):
    names = ["NotoSans-Bold.ttf", "BeVietnamPro-Bold.ttf", "DejaVuSans-Bold.ttf"] if bold \
        else ["NotoSans-Regular.ttf", "BeVietnamPro-Regular.ttf", "DejaVuSans.ttf"]
    for n in names:
        hits = glob.glob(f"/usr/share/fonts/**/{n}", recursive=True) + \
            glob.glob(str(HERE / "assets" / n))
        if hits:
            return hits[0]
    raise RuntimeError("Không tìm thấy font hỗ trợ tiếng Việt (cài fonts-noto-core)")


FONT_BOLD, FONT_REG = find_font(True), find_font(False)
SUB_FONT_NAME = "Noto Sans" if "Noto" in FONT_BOLD else "DejaVu Sans"


# ------------------------------------------------------------------ Supabase
def sb(method, path, **kw):
    headers = {"apikey": SB_KEY, "Authorization": f"Bearer {SB_KEY}"}
    headers.update(kw.pop("headers", {}))
    r = requests.request(method, f"{SB_URL}{path}", headers=headers, timeout=120, **kw)
    if r.status_code >= 300:
        raise RuntimeError(f"Supabase {method} {path} -> {r.status_code}: {r.text[:300]}")
    return r


def set_status(**fields):
    if SAMPLE_MODE:
        print("[sample] status:", fields)
        return
    sb("PATCH", f"/rest/v1/videos?id=eq.{VIDEO_ID}", json=fields,
       headers={"Content-Type": "application/json", "Prefer": "return=minimal"})


def load_job():
    if SAMPLE_MODE:
        name = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--file=")),
                    "samples/tin_nhanh.json")
        return json.loads((HERE / name).read_text(encoding="utf-8"))
    rows = sb("GET", f"/rest/v1/videos?id=eq.{VIDEO_ID}&select=*").json()
    if not rows:
        raise RuntimeError(f"Không tìm thấy video {VIDEO_ID}")
    return rows[0]


# ------------------------------------------------------------------ tiện ích
def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Lệnh lỗi: {' '.join(cmd[:6])}...\n{p.stderr[-1500:]}")
    return p.stdout


def duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip())


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


ARROWS = {"→": "»", "⇒": "»", "➜": "»", "➡": "»", "->": "»", "=>": "»", "←": "«", "↑": "tăng", "↓": "giảm",
          "–": "-", "—": "-", "“": '"', "”": '"', "‘": "'", "’": "'", "…": "..."}


def clean_text(text):
    """Đổi ký hiệu font không có (mũi tên, emoji) sang ký tự hiển thị được."""
    s = str(text or "")
    for k, v in ARROWS.items():
        s = s.replace(k, v)
    s = "".join(ch for ch in s if ord(ch) < 0x2190 or ch in "»«")  # bỏ emoji/biểu tượng lạ
    return re.sub(r"\s+", " ", s).strip()


def wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        if draw.textlength(test, font=font) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


# ------------------------------------------------------------------ lồng tiếng
async def _tts(text, out, voice, rate):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate).save(str(out))


def tts(text, out, voice=None, rate=None):
    for attempt in range(3):
        try:
            asyncio.run(_tts(text, out, voice or VOICE, rate or RATE))
            if out.exists() and out.stat().st_size > 1000:
                return
        except Exception as e:  # mạng chập chờn -> thử lại
            print("TTS lỗi, thử lại:", e)
    raise RuntimeError("Không tạo được giọng đọc")


# ------------------------------------------------------------------ hình ảnh
def pixabay_image(keyword, out):
    """Ảnh chụp thật từ Pixabay (miễn phí), ưu tiên khổ dọc."""
    if not PIXABAY_KEY or not keyword:
        return False
    try:
        for orient in ("vertical", "all"):
            r = requests.get("https://pixabay.com/api/", timeout=30, params={
                "key": PIXABAY_KEY, "q": keyword[:100], "image_type": "photo", "orientation": orient,
                "safesearch": "true", "per_page": 12, "order": "popular"})
            hits = [h for h in r.json().get("hits", []) if h.get("largeImageURL")]
            # chỉ nhận ảnh có nhãn khớp đủ từ khoá, bỏ ảnh có thương hiệu -> tránh ảnh lạc đề
            words = [w for w in re.findall(r"[a-z]+", keyword.lower()) if len(w) > 2]
            need = min(2, len(words))
            brands = ("nike", "adidas", "apple", "iphone", "coca", "pepsi", "samsung", "logo", "brand", "mcdonald")
            good = []
            for h in hits:
                tags = h.get("tags", "").lower()
                if any(b in tags for b in brands):
                    continue
                score = sum(1 for w in words if w[:5] in tags)
                if score >= need:
                    good.append((score, h))
            good.sort(key=lambda x: -x[0])
            if good:
                h = random.choice([g[1] for g in good[:3]])
                out.write_bytes(requests.get(h["largeImageURL"], timeout=60).content)
                Image.open(out).verify()
                USED_STOCK.add("Pixabay")
                print(f"  ảnh Pixabay: {keyword}")
                return True
    except Exception as e:
        print("Pixabay lỗi:", e)
    return False


USED_IDS = set()
VISION_MODELS = [m.strip() for m in (os.getenv("AI_VISION_MODELS") or "gemini-3-flash,gemini-3.8-flash,gemini-2.5-flash").split(",") if m.strip()]


def vision_pick(desc, thumbs):
    """Nhờ model AI có thị giác chọn ảnh đúng chủ đề nhất trong các ảnh ứng viên. -1 = không ảnh nào hợp."""
    if not AI_API_KEY or not thumbs:
        print("  thị giác: thiếu khoá AI hoặc ảnh")
        return None
    import base64
    content = [{"type": "text", "text":
                f"Mô tả ảnh nền cần cho video tài chính: \"{desc}\".\nDưới đây là {len(thumbs)} ảnh ứng viên đánh số từ 0. "
                "Chọn ảnh khớp mô tả nhất về chủ thể và bối cảnh (không có logo thương hiệu, không chữ lớn, không lạc đề). "
                "Nếu không ảnh nào thật sự khớp, trả -1. Chỉ trả về đúng một số nguyên."}]
    for b in thumbs:
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}})
    for model in VISION_MODELS:
        try:
            r = requests.post(f"{AI_BASE_URL}/chat/completions", headers={"Authorization": f"Bearer {AI_API_KEY}"},
                              json={"model": model, "temperature": 0, "max_tokens": 20,
                                    "messages": [{"role": "user", "content": content}]}, timeout=90)
            txt = (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
            m = re.search(r"-?\d+", str(txt))
            if m:
                v = int(m.group())
                if v == len(thumbs):              # model đếm từ 1
                    v -= 1
                print(f"  thị giác ({model}) chọn {v}/{len(thumbs)}")
                return v if -1 <= v < len(thumbs) else None
            print(f"  thị giác ({model}) không rõ:", str(txt)[:80] or r.text[:120])
        except Exception as e:
            print(f"  thị giác ({model}) lỗi:", e)
    return None


def stock_image(keyword, out, desc=None, force=False):
    """Ảnh thật: lấy ứng viên từ Pexels/Pixabay, AI thị giác chọn ảnh đúng chủ đề; không hợp -> để AI vẽ."""
    cands = stock_candidates(keyword)
    cands = [c for c in cands if c["id"] not in USED_IDS][:6]
    if not cands:
        return False
    thumbs = []
    for c in cands:
        try:
            thumbs.append(requests.get(c["thumb"], timeout=30).content)
        except Exception:
            thumbs.append(b"")
    ok = [(c, t) for c, t in zip(cands, thumbs) if len(t) > 1000]
    print(f"  ứng viên ảnh '{keyword}': {len(cands)}, tải được {len(ok)}")
    if force and ok:                         # AI vẽ không được: lấy ảnh kho đầu tiên còn hơn để trống
        pick = 0
    else:
        pick = vision_pick(desc or keyword, [t for _, t in ok]) if ok else None
    if pick == -1:
        print(f"  ảnh kho lạc đề, bỏ: {keyword}")
        return False
    if pick is None:                         # không hỏi được AI: giữ cách lọc theo nhãn cũ
        if PEXELS_KEY and pexels_image(keyword, out):
            USED_STOCK.add("Pexels")
            return True
        return pixabay_image(keyword, out)
    c = ok[pick][0]
    try:
        out.write_bytes(requests.get(c["full"], timeout=60).content)
        Image.open(out).verify()
        USED_IDS.add(c["id"])
        USED_STOCK.add(c["src"])
        print(f"  ảnh {c['src']} (AI chọn #{pick}): {keyword}")
        return True
    except Exception as e:
        print("Tải ảnh kho lỗi:", e)
        return False


def stock_candidates(keyword):
    out = []
    if PEXELS_KEY and keyword:
        try:
            r = requests.get("https://api.pexels.com/v1/search", timeout=30, headers={"Authorization": PEXELS_KEY},
                             params={"query": keyword, "orientation": "portrait", "per_page": 6})
            for ph in r.json().get("photos", []):
                out.append({"id": f"px{ph['id']}", "thumb": ph["src"]["medium"], "full": ph["src"]["large2x"], "src": "Pexels"})
        except Exception as e:
            print("Pexels lỗi:", e)
    if PIXABAY_KEY and keyword:
        try:
            r = requests.get("https://pixabay.com/api/", timeout=30, params={
                "key": PIXABAY_KEY, "q": keyword[:100], "image_type": "photo", "safesearch": "true", "per_page": 8,
                "order": "popular"})
            brands = ("nike", "adidas", "apple", "iphone", "coca", "pepsi", "samsung", "logo", "brand", "mcdonald")
            for h in r.json().get("hits", []):
                if h.get("largeImageURL") and not any(b in h.get("tags", "").lower() for b in brands):
                    out.append({"id": f"pb{h['id']}", "thumb": h.get("webformatURL") or h["previewURL"],
                                "full": h["largeImageURL"], "src": "Pixabay"})
        except Exception as e:
            print("Pixabay lỗi:", e)
    return out


def pexels_image(keyword, out):
    if not PEXELS_KEY or not keyword:
        return False
    try:
        r = requests.get("https://api.pexels.com/v1/search",
                         params={"query": keyword, "orientation": "portrait", "per_page": 8},
                         headers={"Authorization": PEXELS_KEY}, timeout=30)
        photos = r.json().get("photos", [])
        if not photos:
            return False
        src = random.choice(photos[:5])["src"].get("large2x")
        img = requests.get(src, timeout=60).content
        out.write_bytes(img)
        return True
    except Exception as e:
        print("Pexels lỗi:", e)
        return False


def ai_image(prompt, out):
    """Tạo ảnh nền bằng model AI (API kiểu OpenAI /images/generations). Thử lại 1 vòng nếu lỗi."""
    if not AI_API_KEY or not prompt:
        return False
    import base64
    for attempt in range(2):
        if attempt:
            time.sleep(8)
        for model in AI_IMAGE_MODELS:
            try:
                r = requests.post(f"{AI_BASE_URL}/images/generations",
                                  headers={"Authorization": f"Bearer {AI_API_KEY}"},
                                  json={"model": model, "prompt": prompt + IMG_STYLE,
                                        "size": "1024x1536", "n": 1}, timeout=240)
                d = (r.json().get("data") or [{}])[0]
                if d.get("b64_json"):
                    out.write_bytes(base64.b64decode(d["b64_json"]))
                elif d.get("url"):
                    out.write_bytes(requests.get(d["url"], timeout=120).content)
                else:
                    print(f"Ảnh AI ({model}) lỗi:", r.status_code, r.text[:200])
                    continue
                Image.open(out).verify()
                print(f"  ảnh AI: {model}")
                return True
            except Exception as e:
                print(f"Ảnh AI ({model}) lỗi:", e)
    return False


def prefetch_images(scenes, tpl, work):
    """Tạo trước ảnh nền cho mọi cảnh, chạy song song cho nhanh."""
    from concurrent.futures import ThreadPoolExecutor
    def job(i):
        sc, raw = scenes[i], work / f"raw{i}.jpg"
        src = "gradient"
        if ai_image(sc.get("image_prompt") or sc.get("image_keyword", ""), raw):
            src = "ai"
        elif tpl.get("bg_mode", "photo") == "photo" and pexels_image(sc.get("image_keyword", ""), raw):
            src = "pexels"
        else:
            gradient_bg(raw, f"{VIDEO_ID}-{i}", tpl.get("gradient"))
        return src
    with ThreadPoolExecutor(max_workers=3) as ex:
        return list(ex.map(job, range(len(scenes))))


def gradient_bg(out, seed, colors=None):
    random.seed(seed)
    palettes = [((10, 25, 47), (19, 78, 94)), ((20, 20, 35), (70, 30, 90)),
                ((8, 40, 30), (20, 90, 60)), ((40, 15, 15), (110, 40, 30))]
    a, b = (tuple(colors[0]), tuple(colors[1])) if colors else random.choice(palettes)
    small = Image.new("RGB", (W // 8, H // 8))
    px = small.load()
    for y in range(small.height):
        t = y / small.height
        for x in range(small.width):
            k = min(1, t * 0.8 + x / small.width * 0.2)
            px[x, y] = tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))
    small.resize((W, H), Image.BILINEAR).save(out)


def prepare_background(src, out, darken=0.45):
    img = Image.open(src).convert("RGB")
    s = max(W / img.width, H / img.height)
    img = img.resize((math.ceil(img.width * s), math.ceil(img.height * s)), Image.LANCZOS)
    l, t = (img.width - W) // 2, (img.height - H) // 2
    img = img.crop((l, t, l + W, t + H))
    Image.blend(img, Image.new("RGB", (W, H), (0, 0, 0)), float(darken)).save(out)


def text_center(d, y, text, font, fill):
    tw = d.textlength(text, font=font)
    d.text(((W - tw) / 2, y), text, font=font, fill=fill)


def boxed_title(img, d, text, y0, size, color, brand):
    f = ImageFont.truetype(FONT_BOLD, size)
    lines = wrap(d, text, f, W - 200)[:4]
    lh = int(size * 1.25)
    box_h = lh * len(lines) + 70
    img.alpha_composite(Image.new("RGBA", (W - 100, box_h), (0, 0, 0, 150)), (50, y0))
    d.rectangle((50, y0, 62, y0 + box_h), fill=brand)
    for i, ln in enumerate(lines):
        d.text((100, y0 + 35 + i * lh), ln, font=f, fill=color)
    return y0 + box_h


def overlay_png(scene, idx, total, channel, tpl, out):
    """Lớp chữ tĩnh theo loại cảnh: hook | headline | number | list | cta."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    brand = hex_rgb(tpl.get("brand_color") or BRAND) + (255,)
    white = (255, 255, 255, 255)
    kind = scene.get("type") or ("hook" if idx == 0 else "headline")
    text = clean_text(scene.get("on_screen_text", ""))
    channel = clean_text(channel)

    # đầu trang: thanh tiến độ + tên kênh + ngày
    seg = (W - 140) / total
    for i in range(total):
        d.rectangle((70 + i * seg + 4, 60, 70 + (i + 1) * seg - 4, 68),
                    fill=brand if i <= idx else (255, 255, 255, 80))
    today = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%d/%m/%Y")
    d.text((70, 120), f"{channel.upper()}  •  {today}",
           font=ImageFont.truetype(FONT_BOLD, 34), fill=(255, 255, 255, 230))
    d.rectangle((70, 172, 190, 178), fill=brand)

    if kind == "hook":
        boxed_title(img, d, text.upper(), 300, 84 if len(text) < 40 else 72, brand, brand)

    elif kind == "number":
        trend = scene.get("trend", "neutral")
        col = {"up": tpl.get("up_color", "#22C55E"), "down": tpl.get("down_color", "#EF4444")} \
            .get(trend)
        col = hex_rgb(col) + (255,) if col else brand
        num = clean_text(scene.get("number")) or text
        size = 230 if len(num) <= 6 else (170 if len(num) <= 9 else 120)
        fnum = ImageFont.truetype(FONT_BOLD, size)
        y = 470
        text_center(d, y, num, fnum, col)
        cx, ay = W / 2, y - 60  # mũi tên vẽ bằng hình, không phụ thuộc font
        if trend == "up":
            d.polygon([(cx - 55, ay + 20), (cx + 55, ay + 20), (cx, ay - 70)], fill=col)
        elif trend == "down":
            d.polygon([(cx - 55, ay - 70), (cx + 55, ay - 70), (cx, ay + 20)], fill=col)
        label = clean_text(scene.get("number_label")) or text
        fl = ImageFont.truetype(FONT_BOLD, 58)
        for i, ln in enumerate(wrap(d, label, fl, W - 180)[:3]):
            text_center(d, y + size + 40 + i * 74, ln, fl, white)

    elif kind == "list":
        n = str(scene.get("index") or idx)
        fb = ImageFont.truetype(FONT_BOLD, 120)
        d.ellipse((70, 290, 270, 490), fill=brand)
        tw = d.textlength(n, font=fb)
        d.text((170 - tw / 2, 312), n, font=fb, fill=(0, 0, 0, 255))
        boxed_title(img, d, text, 540, 74, white, brand)

    elif kind == "cta":
        fc = ImageFont.truetype(FONT_BOLD, 96)
        lines = wrap(d, channel.upper(), fc, W - 160)[:2]
        for i, ln in enumerate(lines):
            text_center(d, 520 + i * 115, ln, fc, brand)
        fs = ImageFont.truetype(FONT_BOLD, 54)
        y = 540 + len(lines) * 115
        for i, ln in enumerate(wrap(d, text or "Theo dõi để cập nhật mỗi ngày", fs, W - 200)[:3]):
            text_center(d, y + i * 70, ln, fs, white)

    else:  # headline
        boxed_title(img, d, text, 300, 84 if len(text) < 40 else 72, white, brand)

    f_disc = ImageFont.truetype(FONT_REG, 28)
    text_center(d, H - 90, "Thông tin tham khảo, không phải khuyến nghị đầu tư",
                f_disc, (255, 255, 255, 170))
    img.save(out)


# ------------------------------------------------------------------ phụ đề
def chunk_text(text, max_words=7):
    parts = re.split(r"(?<=[\.\!\?,;:])\s+", text.strip())
    chunks = []
    for p in parts:
        words = p.split()
        for i in range(0, len(words), max_words):
            chunks.append(" ".join(words[i:i + max_words]))
    return [c for c in chunks if c]


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


# ------------------------------------------------------------------ dựng video
def render_scene(i, scene, total, channel, tpl, work):
    audio = work / f"a{i}.mp3"
    tts(scene["narration"], audio, os.getenv("TTS_VOICE") or tpl.get("voice"),
        os.getenv("TTS_RATE") or tpl.get("rate"))
    speech = duration(audio)
    dur = speech + 0.35

    raw, bg = work / f"raw{i}.jpg", work / f"bg{i}.png"
    src = scene.get("_bg_src", "gradient")
    if src == "gradient":
        darken = 0
    elif tpl.get("bg_mode", "photo") == "photo":
        darken = tpl.get("darken", 0.45)
    else:  # mẫu nhấn mạnh con số: làm tối ảnh hơn để số nổi bật
        darken = max(float(tpl.get("darken", 0.35)), 0.6)
    prepare_background(raw, bg, darken)
    ov = work / f"ov{i}.png"
    overlay_png(scene, i, total, channel, tpl, ov)

    frames = math.ceil(dur * FPS) + 2
    zoom_in = i % 2 == 0
    z = "min(zoom+0.0007,1.15)" if zoom_in else "if(eq(on,1),1.15,max(zoom-0.0007,1.0))"
    vf = (f"[0:v]scale={W*2}:{H*2},zoompan=z='{z}':d={frames}:"
          f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={W}x{H}:fps={FPS}[bg];"
          f"[bg][1:v]overlay=0:0,format=yuv420p[v]")
    out = work / f"s{i}.mp4"
    run(["ffmpeg", "-y", "-i", str(bg), "-i", str(ov), "-i", str(audio),
         "-filter_complex", vf, "-map", "[v]", "-map", "2:a",
         "-af", "apad", "-t", f"{dur:.3f}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-r", str(FPS),
         "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", str(out)])
    return out, speech, dur


USED_VIDS = set()


def _find_video(kw):
    """Tìm 1 đoạn video kho (Pexels nếu có khoá, không thì Pixabay). Trả về (id, link mp4) hoặc None."""
    if PEXELS_KEY:
        try:
            r = requests.get("https://api.pexels.com/videos/search", timeout=30, headers={"Authorization": PEXELS_KEY},
                             params={"query": kw, "orientation": "portrait", "per_page": 6, "size": "medium"})
            for v in r.json().get("videos", []):
                if f"px{v.get('id')}" in USED_VIDS or not 4 <= (v.get("duration") or 0) <= 60:
                    continue
                fs = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4"
                      and 1000 <= (f.get("height") or 0) <= 2200]
                fs.sort(key=lambda f: abs((f.get("height") or 0) - 1920))
                if fs:
                    return f"px{v['id']}", fs[0]["link"]
        except Exception as e:
            print("Pexels video lỗi:", e)
    if PIXABAY_KEY:
        try:
            r = requests.get("https://pixabay.com/api/videos/", timeout=30,
                             params={"key": PIXABAY_KEY, "q": kw[:90], "per_page": 8, "safesearch": "true"})
            for v in r.json().get("hits", []):
                if f"pb{v.get('id')}" in USED_VIDS or not 4 <= (v.get("duration") or 0) <= 60:
                    continue
                vs = v.get("videos") or {}
                for q in ("large", "medium"):
                    f = vs.get(q) or {}
                    if f.get("url") and (f.get("height") or 0) >= 720:
                        return f"pb{v['id']}", f["url"]
        except Exception as e:
            print("Pixabay video lỗi:", e)
    return None


def stock_videos(script, images, work, max_n=3):
    """Thỉnh thoảng chèn đoạn video thật (Pexels) làm nền cho vài cảnh chữ/ảnh để đỡ nhàm. Tách sẵn thành khung jpg."""
    if not (PEXELS_KEY or PIXABAY_KEY):
        return 0
    beats = script.get("beats") or []
    specs = script.get("images") or {}
    pool = [v.get("pexels") for k, v in specs.items() if isinstance(v, dict) and v.get("pexels") and not str(k).startswith("_")]
    cand, used_kw = [], set()
    for i, b in enumerate(beats):
        if i < 2 or b.get("kind") not in ("headline", "photos", "number", "quote", "list", "compare", "chapter",
                                          "dossier", "flow", "bars", "people"):
            continue
        sp = specs.get(b.get("bg_img")) if b.get("bg_img") else None
        kw = sp.get("pexels") if isinstance(sp, dict) else None
        if not kw:                                   # cảnh không có ảnh nền: mượn từ khoá ảnh chưa dùng
            kw = next((x for x in pool if x not in used_kw), None)
        if kw:
            used_kw.add(kw)
            cand.append((i, kw))
    print(f"  ứng viên video kho: {len(cand)}")
    if not cand:
        return 0
    step = max(1, len(cand) // max_n)
    pick = cand[::step][:max_n]
    n = 0
    for i, kw in pick:
        try:
            best = _find_video(kw)
            if not best:
                print(f"  không có video kho cho '{kw}'")
                continue
            vid, link = best
            mp4 = work / f"vid{i}.mp4"
            mp4.write_bytes(requests.get(link, timeout=120).content)
            d = work / f"vid{i}"
            d.mkdir(exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-t", "7", "-i", str(mp4), "-vf",
                            "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30",
                            "-q:v", "4", str(d / "f%04d.jpg")], check=True, timeout=300)
            if len(list(d.glob("f*.jpg"))) < 10:
                continue
            k = f"_vid{i}"
            images[k] = d
            beats[i]["bg_video"] = k
            USED_VIDS.add(vid)
            n += 1
            print(f"  video kho {vid} cho cảnh {i + 1}: {kw}")
        except Exception as e:
            print("Video kho lỗi:", kw, e)
    return n



def build_video(job, work):
    script = job["script"]
    if script.get("style") == "motion":   # mẫu motion graphics kiểu Tình Báo Thị Trường
        import motion
        print("Mẫu video: tinh_bao (motion)")
        try:
            import evidence
            prop_keys = evidence.add_props(script)
        except Exception as e:
            print("Bỏ qua vật thể 3D:", e)
            prop_keys = []
        images, ai_keys = motion.collect_images(script, work, gen=ai_image if AI_API_KEY else None,
                                                pexels=stock_image if (PEXELS_KEY or PIXABAY_KEY) else None)
        try:                                   # thỉnh thoảng chèn video thật cho đỡ nhàm
            print("Video kho:", stock_videos(script, images, work))
        except Exception as e:
            print("Bỏ qua video kho:", e)
        try:                                   # tư liệu thật: chụp báo gốc + cắt nền ảnh người
            import evidence
            evidence.news_shots(script, work)
            for k, v in evidence.cutouts(script, images, work).items():
                images[k + "__cut"] = v
            for k, v in evidence.prop_cutouts(prop_keys, images, work).items():
                images[k + "__cut"] = v
        except Exception as e:
            print("Bỏ qua tư liệu thật:", e)
        out = motion.build(script, work, images, work / "final.mp4", use_tts=True, workers=2, ai_keys=ai_keys)
        try:
            motion.make_thumbnail(script, images, work / "thumb.jpg", ai_keys)
            print("Đã tạo thumbnail")
        except Exception as e:
            print("Lỗi tạo thumbnail:", e)
        return out
    scenes = script["scenes"]
    channel = script.get("channel_name") or "Tài chính Việt"
    tpl = script.get("template") or {}
    print("Mẫu video:", job.get("template_id") or tpl.get("id") or "mặc định")
    sources = prefetch_images(scenes, tpl, work)
    print("Nguồn ảnh nền:", sources)
    for sc, src in zip(scenes, sources):
        sc["_bg_src"] = src
    clips, srt, t = [], [], 0.0
    for i, sc in enumerate(scenes):
        print(f"Cảnh {i + 1}/{len(scenes)}: {sc.get('on_screen_text', '')}")
        clip, speech, dur = render_scene(i, sc, len(scenes), channel, tpl, work)
        clips.append(clip)
        chunks = chunk_text(clean_text(sc["narration"]))
        total_chars = sum(len(c) for c in chunks) or 1
        cur = t
        for c in chunks:
            seg = speech * len(c) / total_chars
            srt.append((cur, cur + seg, c))
            cur += seg
        t += duration(clip)

    (work / "list.txt").write_text("".join(f"file '{c.name}'\n" for c in clips))
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy",
         "joined.mp4"], cwd=work)

    (work / "subs.srt").write_text("\n".join(
        f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{txt}\n" for n, (a, b, txt) in enumerate(srt, 1)),
        encoding="utf-8")
    style = (f"FontName={SUB_FONT_NAME},FontSize=12,Bold=1,PrimaryColour=&H00FFFFFF,"
             "OutlineColour=&H00000000,BorderStyle=1,Outline=2.5,Shadow=0,"
             "Alignment=2,MarginV=75,MarginL=20,MarginR=20")
    sub = f"[0:v]subtitles=subs.srt:force_style='{style}'[v]"
    cmd = ["ffmpeg", "-y", "-i", "joined.mp4"]
    if MUSIC.exists():
        cmd += ["-stream_loop", "-1", "-i", str(MUSIC), "-filter_complex",
                sub + ";[1:a]volume=0.08[m];[0:a][m]amix=inputs=2:duration=first:"
                "dropout_transition=0:normalize=0[a]", "-map", "[v]", "-map", "[a]",
                "-c:a", "aac", "-b:a", "160k"]
    else:
        cmd += ["-filter_complex", sub, "-map", "[v]", "-map", "0:a", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "final.mp4"]
    run(cmd, cwd=work)
    return work / "final.mp4"


# ------------------------------------------------------------------ main
def main():
    if not SAMPLE_MODE and not (VIDEO_ID and SB_URL and SB_KEY):
        sys.exit("Thiếu VIDEO_ID / SUPABASE_URL / SUPABASE_SERVICE_KEY")
    job = load_job()
    set_status(status="rendering", error=None)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        final = build_video(job, work)
        size_mb = final.stat().st_size / 1e6
        if size_mb > 44:                       # Supabase giới hạn 50 MB/file -> nén lại theo bitrate
            dur = duration(final)
            vbr = int((42e6 * 8 / dur - 160e3) / 1000)
            small = work / "final_small.mp4"
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(final), "-c:v", "libx264", "-preset", "medium",
                 "-b:v", f"{vbr}k", "-maxrate", f"{int(vbr * 1.3)}k", "-bufsize", f"{vbr * 2}k",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(small)])
            print(f"Nén lại: {size_mb:.1f} MB -> {small.stat().st_size / 1e6:.1f} MB")
            final.unlink()
            small.rename(final)
            size_mb = final.stat().st_size / 1e6
        print(f"Video xong: {duration(final):.1f}s, {size_mb:.1f} MB")
        if SAMPLE_MODE:
            dest = HERE / f"sample_{job.get('template_id', 'output')}.mp4"
            dest.write_bytes(final.read_bytes())
            print("Đã lưu", dest)
            return
        name = f"{VIDEO_ID}.mp4"
        with open(final, "rb") as f:
            sb("POST", f"/storage/v1/object/videos/{name}", data=f,
               headers={"Content-Type": "video/mp4", "x-upsert": "true"})
        thumb = work / "thumb.jpg"
        if thumb.exists():
            global THUMB_URL
            with open(thumb, "rb") as f:
                sb("POST", f"/storage/v1/object/videos/{VIDEO_ID}.jpg", data=f,
                   headers={"Content-Type": "image/jpeg", "x-upsert": "true"})
            THUMB_URL = f"{SB_URL}/storage/v1/object/public/videos/{VIDEO_ID}.jpg"
    public_url = f"{SB_URL}/storage/v1/object/public/videos/{name}"
    extra = {}
    if THUMB_URL:
        extra["thumbnail_url"] = THUMB_URL
    credits = [c for c in ("Pixabay", "Pexels") if c in USED_STOCK]
    if (job.get("script") or {}).get("style") == "motion":
        credits.append("NASA Earth Observatory (bản đồ vệ tinh)") if any(
            b.get("kind") == "map" for b in job["script"].get("beats", [])) else None
    desc = job.get("description") or ""
    if credits and "Ảnh:" not in desc:
        extra["description"] = (desc + "\nẢnh: " + ", ".join(credits)).strip()[:4990]
    set_status(status="rendered", video_url=public_url, **extra)

    if WEBHOOK_URL and "/webhook" in WEBHOOK_URL:   # lưu video + thumbnail lên Google Drive (n8n)
        try:
            drive = WEBHOOK_URL.split("/webhook")[0] + "/webhook/luu-drive"
            r = requests.post(drive, json={"video_id": VIDEO_ID}, headers={"X-Webhook-Secret": WEBHOOK_SECRET},
                              timeout=180)
            print("Lưu Drive:", r.status_code, r.text[:200])
        except Exception as e:
            print("Lưu Drive lỗi:", e)
    if WEBHOOK_URL:
        r = requests.post(WEBHOOK_URL, json={"video_id": VIDEO_ID, "status": "rendered"},
                          headers={"X-Webhook-Secret": WEBHOOK_SECRET}, timeout=60)
        print("Webhook n8n:", r.status_code)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc(); print("LỖI:", e)
        try:
            set_status(status="failed", error=str(e)[:1500])
        except Exception as e2:
            print("Không cập nhật được trạng thái lỗi:", e2)
        sys.exit(1)
