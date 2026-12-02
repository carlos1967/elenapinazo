"""Render ELENA PINAZO gold hardware (name plate + numbered hang tag) at high resolution.

All shapes are built as height maps and lit like polished gold, so the engraved
lettering gets real walls (shadow on top edge, light on bottom edge) and a dark fill.
"""
import subprocess, io, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGO_SVG = os.path.join(ROOT, 'elena-assets', 'elena-pinazo-logo.svg')
FONT_DIR = os.path.join(ROOT, 'fonts')

GOLD_RAMP = [(0.00, (34, 21, 6)), (0.22, (92, 63, 22)), (0.45, (160, 118, 50)),
             (0.65, (206, 165, 92)), (0.80, (236, 207, 140)), (0.92, (250, 232, 184)),
             (1.00, (255, 249, 232))]


def ramp(L, pts=GOLD_RAMP):
    L = np.clip(L, 0, 1)
    xs = np.array([p[0] for p in pts]); cols = np.array([p[1] for p in pts], float)
    out = np.stack([np.interp(L, xs, cols[:, c]) for c in range(3)], -1)
    return out


def logo_mask(width):
    """Alpha mask (float 0..1) of the vector wordmark rendered at `width` px."""
    png = subprocess.run(['rsvg-convert', '-w', str(width), LOGO_SVG], check=True,
                         capture_output=True).stdout
    im = Image.open(io.BytesIO(png)).convert('RGBA')
    return np.asarray(im)[:, :, 3].astype(np.float32) / 255.0


def text_mask(text, font_file, size, tracking=0.0, wght=None):
    f = ImageFont.truetype(os.path.join(FONT_DIR, font_file), size)
    if wght is not None:
        try:
            f.set_variation_by_axes([wght])
        except Exception:
            pass
    # draw char by char for tracking
    widths = [f.getlength(c, features=['lnum']) for c in text]
    total = sum(widths) + tracking * size * (len(text) - 1)
    asc, desc = f.getmetrics()
    W = int(total + size * 0.2); H = int(asc + desc + size * 0.1)
    im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im)
    x = size * 0.1
    for c, w in zip(text, widths):
        d.text((x, size * 0.05), c, font=f, fill=255, features=['lnum'])
        x += w + tracking * size
    a = np.asarray(im).astype(np.float32) / 255.0
    ys, xs = np.where(a > 0.02)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def place(canvas, mask, cx, cy):
    h, w = mask.shape
    x0 = int(round(cx - w / 2)); y0 = int(round(cy - h / 2))
    canvas[y0:y0 + h, x0:x0 + w] = np.maximum(canvas[y0:y0 + h, x0:x0 + w], mask)


def shade(shape, engr, H, *, bevel, depth=0.55, fill=(22, 14, 5), fill_amt=0.92,
          light=(-0.30, -0.62, 0.72), env_center=0.30, seed=7, brushed=True, frost=0.0):
    """shape: float mask of the metal piece (0..1). engr: engraving mask (0..1)."""
    rng = np.random.default_rng(seed)
    hh, ww = shape.shape
    m8 = (shape > 0.5).astype(np.uint8)
    d = cv2.distanceTransform(m8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    t = np.clip(d / bevel, 0, 1)
    height = (t * t * (3 - 2 * t)) * 1.0           # smooth bevel up to the plateau
    height = cv2.GaussianBlur(height.astype(np.float32), (0, 0), 1.2)
    sw = max(0.9, H / 520.0)                         # wall softness scales with render size
    eb = cv2.GaussianBlur(engr, (0, 0), sw)
    height = height - depth * (bevel / 6.0) / (bevel / 1.6) * eb * 6.0 * (height > 0.97)
    k = 1.0 / bevel * 3.2
    gy, gx = np.gradient(height)
    nx, ny, nz = -gx / k * 0 - gx * (bevel / 1.6), -gy * (bevel / 1.6), np.ones_like(height)
    n = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2); nx, ny, nz = nx / n, ny / n, nz / n
    L = np.array(light, float); L /= np.linalg.norm(L)
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    # reflection of a studio softbox: brightness band along y, shifted by the normal
    yy = (np.arange(hh)[:, None] / H) + np.zeros((1, ww))
    xx = np.zeros((hh, 1)) + np.arange(ww)[None, :] / max(ww, 1)
    u = yy + ny * 1.9
    v = xx + nx * 1.2
    env = 0.50 + 0.40 * np.exp(-((u - env_center) / 0.16) ** 2) - 0.20 * np.clip(u - 0.55, 0, 1)
    env += 0.06 * np.sin(v * 3.1 + 0.4)
    # specular from the key light
    rz = 2 * nz * (nx * L[0] + ny * L[1] + nz * L[2]) - L[2]
    spec = np.clip(rz, 0, 1) ** 60
    lum = env * (0.62 + 0.38 * diff) + 0.55 * spec
    if brushed:
        noise = rng.normal(0, 1, (hh, ww)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=max(10, ww / 160), sigmaY=0.6)
        noise /= (noise.std() + 1e-6)
        lum += 0.011 * noise
    col = ramp(lum)
    # engraved floor: dark lacquer fill with a faint satin sheen, walls keep the metal shading
    core = np.clip((engr - 0.15) / 0.55, 0, 1) * fill_amt
    floor = np.array(fill, float)[None, None, :] * (0.85 + 0.35 * env[..., None])
    if frost:
        floor = floor * (1 - frost) + ramp(0.62 + 0.0 * lum) * frost
    col = col * (1 - core[..., None]) + floor * core[..., None]
    rgb = np.clip(col, 0, 255).astype(np.uint8)
    a = (np.clip(shape, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, a]), 'RGBA')


def rounded_rect(w, h, r, ss=1):
    im = Image.new('L', (w * ss, h * ss), 0)
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], r * ss, fill=255)
    if ss > 1:
        im = im.resize((w, h), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


def render_plate(width=2400, aspect=4.3, logo_fill=0.84, **kw):
    """Slim polished-gold bar, like the real ELENA PINAZO plate, with the wordmark engraved."""
    W = width; H = int(round(W / aspect))
    pad = int(H * 0.12)
    shape = np.zeros((H + 2 * pad, W + 2 * pad), np.float32)
    shape[pad:pad + H, pad:pad + W] = rounded_rect(W, H, int(H * 0.07), ss=2)
    engr = np.zeros_like(shape)
    lm = logo_mask(int(W * logo_fill))
    place(engr, lm, pad + W / 2, pad + H / 2)
    img = shade(shape, engr, H + 2 * pad, bevel=H * 0.085, depth=0.5, **kw)
    return img, (pad, pad, pad + W, pad + H)


def render_tag(width=1500, serial='0001', year='2026', **kw):
    """Arched hang tag (vertical) with hole, logo, serial number and year."""
    W = width; H = int(W * 1.36)
    pad = int(W * 0.08)
    ss = 2
    im = Image.new('L', ((W + 2 * pad) * ss, (H + 2 * pad) * ss), 0)
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = pad * ss, pad * ss, (pad + W) * ss, (pad + H) * ss
    r = W * ss // 2
    d.rounded_rectangle([x0, y0 + r, x1, y1], int(W * 0.06 * ss), fill=255)
    d.ellipse([x0, y0, x1, y0 + 2 * r], fill=255)
    hole_r = int(W * 0.075 * ss); hcx = (x0 + x1) // 2; hcy = y0 + int(W * 0.17 * ss)
    d.ellipse([hcx - hole_r, hcy - hole_r, hcx + hole_r, hcy + hole_r], fill=0)
    im = im.resize((W + 2 * pad, H + 2 * pad), Image.LANCZOS)
    shape = np.asarray(im).astype(np.float32) / 255.0
    engr = np.zeros_like(shape)
    cx = pad + W / 2
    # thin engraved border following the arch
    bord = Image.new('L', im.size, 0); bd = ImageDraw.Draw(bord)
    ins = int(W * 0.055); lw = max(2, int(W * 0.006))
    bx0, by0, bx1, by1 = pad + ins, pad + ins, pad + W - ins, pad + H - ins
    rr = (bx1 - bx0) // 2
    bd.arc([bx0, by0, bx1, by0 + 2 * rr], 180, 360, fill=255, width=lw)
    bd.line([bx0 + lw // 2, by0 + rr, bx0 + lw // 2, by1 - int(W * 0.04)], fill=255, width=lw)
    bd.line([bx1 - lw // 2 - 1, by0 + rr, bx1 - lw // 2 - 1, by1 - int(W * 0.04)], fill=255, width=lw)
    bd.line([bx0, by1 - lw // 2, bx1, by1 - lw // 2], fill=255, width=lw)
    bm = np.asarray(bord).astype(np.float32) / 255.0
    engr = np.maximum(engr, bm)
    bd2 = ImageDraw.Draw(bord)
    # logo
    lm = logo_mask(int(W * 0.70))
    place(engr, lm, cx, pad + H * 0.40)
    # hairline divider with small diamond
    div = np.zeros_like(shape); dv = Image.fromarray((div * 255).astype(np.uint8)); dd = ImageDraw.Draw(dv)
    yd = int(pad + H * 0.485); half = int(W * 0.16)
    dd.line([cx - half, yd, cx - W * 0.025, yd], fill=255, width=lw)
    dd.line([cx + W * 0.025, yd, cx + half, yd], fill=255, width=lw)
    s = W * 0.014
    dd.polygon([(cx, yd - s), (cx + s, yd), (cx, yd + s), (cx - s, yd)], fill=255)
    engr = np.maximum(engr, np.asarray(dv).astype(np.float32) / 255.0)
    # serial
    small = text_mask('PIEZA  Nº', 'Cormorant[wght].ttf', int(W * 0.074), tracking=0.26, wght=600)
    place(engr, small, cx, pad + H * 0.555)
    num = text_mask(serial, 'Cormorant[wght].ttf', int(W * 0.30), tracking=0.06, wght=560)
    place(engr, num, cx, pad + H * 0.68)
    yr = text_mask('HECHO A MANO · ' + year, 'Cormorant[wght].ttf', int(W * 0.056), tracking=0.20, wght=600)
    place(engr, yr, cx, pad + H * 0.865)
    img = shade(shape, engr, H + 2 * pad, bevel=W * 0.035, depth=0.55, env_center=0.34, **kw)
    return img, (pad, pad, pad + W, pad + H), (hcx / ss, hcy / ss, hole_r / ss)


if __name__ == '__main__':
    out = os.path.join(ROOT, 'metal'); os.makedirs(out, exist_ok=True)
    p, box = render_plate()
    p.save(os.path.join(out, 'plate.png'))
    t, box2, hole = render_tag()
    t.save(os.path.join(out, 'tag.png'))
    print(p.size, box, t.size, box2, hole)


def render_text_plate(text, width=1800, aspect=5.2, size_frac=0.36, tracking=0.30, wght=560, **kw):
    """Slim gold bar like the bag plate, engraved with a line of text (e.g. certificate number)."""
    W = width; H = int(round(W / aspect)); pad = int(H * 0.12)
    shape = np.zeros((H + 2 * pad, W + 2 * pad), np.float32)
    shape[pad:pad + H, pad:pad + W] = rounded_rect(W, H, int(H * 0.07), ss=2)
    engr = np.zeros_like(shape)
    tm = text_mask(text, 'Cormorant[wght].ttf', int(H * size_frac * 1.45), tracking=tracking, wght=wght)
    if tm.shape[1] > W * 0.86:
        f = W * 0.86 / tm.shape[1]
        tm = cv2.resize(tm, (int(tm.shape[1] * f), int(tm.shape[0] * f)), interpolation=cv2.INTER_AREA)
    place(engr, tm, pad + W / 2, pad + H / 2)
    return shade(shape, engr, H + 2 * pad, bevel=H * 0.085, depth=0.5, **kw), (pad, pad, pad + W, pad + H)


WAX_RAMP = [(0.00, (40, 22, 6)), (0.25, (96, 62, 22)), (0.50, (150, 106, 48)), (0.70, (190, 146, 78)),
            (0.86, (222, 186, 118)), (1.00, (246, 226, 180))]


def render_seal(diam=1400, ring_text='ELENA PINAZO', center_text='0014', seed=3):
    """Gold sealing wax with a pressed die: ring text around, number in the centre."""
    rng = np.random.default_rng(seed)
    S = int(diam * 1.25); c = S / 2
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    ang = np.arctan2(yy - c, xx - c); r = np.hypot(xx - c, yy - c)
    # irregular blob outline
    R = diam / 2 * (1 + sum(rng.uniform(0.01, 0.035) * np.sin(k * ang + rng.uniform(0, 6.3)) for k in range(2, 9)))
    blob = np.clip((R - r) / 3.0, 0, 1)
    # wax body: dome + spill
    t = np.clip(r / R, 0, 1)
    h = (1 - t ** 3) * 1.0
    # pressed die: circular well
    die_r = diam * 0.36
    well = np.clip((die_r - r) / (diam * 0.012), 0, 1)
    h = h - 0.55 * well
    rim = np.exp(-((r - die_r * 1.035) / (diam * 0.018)) ** 2)
    h = h + 0.25 * rim
    # die engraving (raised in the wax): inner ring line, ring text, number
    eng = np.zeros((S, S), np.float32)
    ring_line = np.exp(-((r - die_r * 0.80) / (diam * 0.004)) ** 2)
    eng = np.maximum(eng, ring_line)
    # ring text drawn letter by letter along the circle
    f = ImageFont.truetype(os.path.join(FONT_DIR, 'Cormorant[wght].ttf'), int(diam * 0.075))
    try: f.set_variation_by_axes([600])
    except Exception: pass
    txt = (ring_text + '  ·  HECHO A MANO  ·  ')
    rad = die_r * 0.90
    n = len(txt); step = 2 * np.pi / n
    layer = Image.new('L', (S, S), 0)
    for i, ch in enumerate(txt):
        if ch == ' ':
            continue
        a = -np.pi / 2 + i * step
        g = Image.new('L', (int(diam * 0.12), int(diam * 0.12)), 0)
        ImageDraw.Draw(g).text((g.width / 2, g.height / 2), ch, font=f, fill=255, anchor='mm')
        g = g.rotate(-np.degrees(a + np.pi / 2), resample=Image.BICUBIC)
        px = c + rad * np.cos(a) - g.width / 2; py = c + rad * np.sin(a) - g.height / 2
        layer.paste(255, (int(px), int(py)), g)
    eng = np.maximum(eng, np.asarray(layer).astype(np.float32) / 255.0)
    num = text_mask(center_text, 'Cormorant[wght].ttf', int(diam * 0.20), tracking=0.04, wght=600)
    place(eng, num, c, c + diam * 0.01)
    small = text_mask('Nº', 'Cormorant[wght].ttf', int(diam * 0.07), tracking=0.1, wght=600)
    place(eng, small, c, c - diam * 0.15)
    h = h + 0.26 * cv2.GaussianBlur(eng, (0, 0), 1.2) * well
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1.5)
    gy, gx = np.gradient(h)
    k = diam / 9.0
    nx, ny, nz = -gx * k, -gy * k, np.ones_like(h)
    nn = np.sqrt(nx ** 2 + ny ** 2 + 1); nx, ny, nz = nx / nn, ny / nn, nz / nn
    L = np.array([-0.35, -0.6, 0.72]); L /= np.linalg.norm(L)
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    rz = 2 * nz * (nx * L[0] + ny * L[1] + nz * L[2]) - L[2]
    spec = np.clip(rz, 0, 1) ** 40
    lum = 0.16 + 0.60 * diff + 0.42 * spec
    noise = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 2.0)
    lum += 0.012 * noise / (noise.std() + 1e-6)
    rgb = ramp(lum, WAX_RAMP)
    a = (blob * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), a]), 'RGBA')
