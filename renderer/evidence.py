"""Tư liệu thật cho video kiểu "Tình Báo Thị Trường":
- chụp trang báo gốc (Playwright) + toạ độ dòng tiêu đề để quét bút dạ quang
- cắt nền ảnh người (rembg) để làm sticker viền trắng
Mọi bước đều có dự phòng: lỗi thì bỏ qua, video vẫn dựng bằng thẻ báo vẽ tay / ảnh thường."""
from pathlib import Path

UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 "
      "(KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1")

JS_CLEAN = """() => {
  for (const el of document.querySelectorAll('body *')) {
    const cs = getComputedStyle(el);
    if (cs.position === 'fixed' || cs.position === 'sticky') el.style.setProperty('display', 'none', 'important');
  }
  for (const sel of ['iframe', '[class*="cookie"]', '[id*="cookie"]', '[class*="popup"]', '[class*="banner"]',
                     '[class*="ads"]', '[id*="ads"]', '[class*="advert"]']) {
    for (const el of document.querySelectorAll(sel)) el.style.setProperty('display', 'none', 'important');
  }
}"""

JS_FIND = """() => {
  const hs = [...document.querySelectorAll('h1')].filter(h => h.innerText.trim().length > 15);
  const h = hs[0];
  if (!h) return null;
  h.scrollIntoView({block: 'start'});
  window.scrollBy(0, -50);
  const r0 = h.getBoundingClientRect();
  const ps = [...document.querySelectorAll('p')].filter(p => {
    const r = p.getBoundingClientRect();
    return p.innerText.trim().length > 80 && r.top > r0.bottom - 5 && r.width > 200;
  }).slice(0, 2);
  let bottom = r0.bottom;
  for (const p of ps) bottom = Math.max(bottom, p.getBoundingClientRect().bottom);
  const W = document.documentElement.clientWidth;
  const top = Math.max(0, r0.top - 34);
  const clip = {x: 0, y: top, width: W, height: Math.min(1250, bottom - top + 36)};
  const rg = document.createRange();
  rg.selectNodeContents(h);
  const hl = [...rg.getClientRects()].filter(r => r.width > 8)
    .map(r => ({x: r.left, y: r.top - top, w: r.width, h: r.height}));
  return {clip, hl, title: h.innerText.trim()};
}"""


HOSTS = {"vnexpress.net": "VnExpress", "cafef.vn": "CafeF", "vietnamnet.vn": "VietNamNet", "tuoitre.vn": "Tuổi Trẻ",
         "thanhnien.vn": "Thanh Niên", "vneconomy.vn": "VnEconomy", "cafebiz.vn": "CafeBiz", "vietstock.vn": "Vietstock",
         "dantri.com.vn": "Dân trí", "vietnamplus.vn": "VietnamPlus", "vov.vn": "VOV", "sggp.org.vn": "SGGP", "nhandan.vn": "Nhân Dân", "baodautu.vn": "Báo Đầu tư", "znews.vn": "Znews", "nld.com.vn": "Người Lao Động", "baochinhphu.vn": "Báo Chính phủ",
         "vtv.vn": "VTV", "laodong.vn": "Lao Động", "tienphong.vn": "Tiền Phong", "vietnambiz.vn": "VietnamBiz",
         "tinnhanhchungkhoan.vn": "Tin nhanh Chứng khoán", "reuters.com": "Reuters", "bloomberg.com": "Bloomberg"}


def source_name(url):
    from urllib.parse import urlparse
    h = urlparse(url).hostname or ""
    h = h[4:] if h.startswith("www.") else h
    return HOSTS.get(h, h)


def news_shots(script, work):
    cards = [c for b in script.get("beats", []) if b.get("kind") == "news"
             for c in b.get("cards", []) if isinstance(c, dict) and str(c.get("url", "")).startswith("http")]
    for c in cards:
        if not str(c.get("source") or "").strip():
            c["source"] = source_name(c["url"])
    if not cards:
        return 0
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        print("Không có Playwright, dùng thẻ báo vẽ tay:", e)
        return 0
    ok = 0
    out = Path(work) / "news"
    out.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as p:
            br = p.chromium.launch(args=["--no-sandbox"])
            ctx = br.new_context(viewport={"width": 520, "height": 1400}, device_scale_factor=2, locale="vi-VN",
                                 user_agent=UA, is_mobile=True, has_touch=True)
            for i, c in enumerate(cards[:5]):
                try:
                    pg = ctx.new_page()
                    pg.goto(c["url"], timeout=30000, wait_until="domcontentloaded")
                    pg.wait_for_timeout(2500)
                    pg.evaluate(JS_CLEAN)
                    info = pg.evaluate(JS_FIND)
                    if not info or info["clip"]["height"] < 120:
                        print("  báo: không tìm thấy tiêu đề", c["url"][:80])
                        pg.close()
                        continue
                    pg.wait_for_timeout(400)
                    path = out / f"n{i}.png"
                    pg.screenshot(path=str(path), clip=info["clip"])
                    c["shot"] = str(path)
                    c["shot_hl"] = [[r["x"] * 2, r["y"] * 2, r["w"] * 2, r["h"] * 2] for r in info["hl"]]
                    ok += 1
                    print("  chụp báo:", info["title"][:70])
                    pg.close()
                except Exception as e:
                    print("  báo lỗi:", str(e)[:120])
            br.close()
    except Exception as e:
        print("Playwright lỗi:", str(e)[:160])
    print(f"Chụp bài báo thật: {ok}/{len(cards)}")
    return ok


def cutouts(script, images, work):
    """Cắt nền ảnh dùng cho ô người (sticker). Trả về {key: đường_dẫn_png}."""
    keys = set()
    for b in script.get("beats", []):
        if b.get("kind") == "board":
            for n in b.get("nodes", []) or []:
                if isinstance(n, dict) and n.get("type") == "person" and n.get("img") in images:
                    keys.add(n["img"])
    if not keys:
        return {}
    try:
        from rembg import new_session, remove
        from PIL import Image
        sess = new_session("u2net_human_seg")
    except Exception as e:
        print("Không cắt nền được (rembg):", e)
        return {}
    res = {}
    for k in keys:
        try:
            src = Image.open(images[k]).convert("RGB")
            src.thumbnail((900, 900))
            cut = remove(src, session=sess)
            bb = cut.getbbox()
            if not bb:
                continue
            cut = cut.crop(bb)
            a = cut.split()[3]
            cover = sum(1 for v in a.getdata() if v > 128) / max(1, cut.width * cut.height)
            if cover < 0.3 or cut.height < 0.4 * src.height or cut.height < 0.8 * cut.width:
                print(f"  bỏ ảnh cắt kém {k}: phủ {cover:.2f}, {cut.width}x{cut.height}")
                continue                      # cắt hỏng (mảnh vụn, không ra dáng người) -> dùng ảnh thường
            p = Path(work) / f"cut_{k}.png"
            cut.save(p)
            res[k] = str(p)
        except Exception as e:
            print("  cắt nền lỗi", k, e)
    print(f"Cắt nền sticker: {len(res)}/{len(keys)}")
    return res
