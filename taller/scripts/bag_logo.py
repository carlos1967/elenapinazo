"""Composite the exact ELENA PINAZO vector wordmark (gold foil) centred in the bag's black band."""
import sys, numpy as np, cv2
from PIL import Image
sys.path.insert(0, '/home/claude/scripts')
import metal

src, out = sys.argv[1], sys.argv[2]
xl, xr = float(sys.argv[3]), float(sys.argv[4])
pt = (float(sys.argv[5]), float(sys.argv[6]))   # top line: y = a*x + b
pb = (float(sys.argv[7]), float(sys.argv[8]))   # bottom line
logo_frac = float(sys.argv[9]) if len(sys.argv) > 9 else 0.72

img = np.asarray(Image.open(src).convert('RGB')).astype(np.float32)
Hh, Ww = img.shape[:2]
top = lambda x: pt[0] * x + pt[1]
bot = lambda x: pb[0] * x + pb[1]
quad = np.float32([[xl, top(xl)], [xr, top(xr)], [xr, bot(xr)], [xl, bot(xl)]])
bw = np.linalg.norm(quad[1] - quad[0]); bh = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
S = 4  # supersample
DW, DH = int(bw * S), int(bh * S)
m = metal.logo_mask(int(DW * logo_frac))
canvas = np.zeros((DH, DW), np.float32)
lh, lw = m.shape
y0 = int(round(DH / 2 - lh / 2)); x0 = int(round(DW / 2 - lw / 2))
canvas[y0:y0 + lh, x0:x0 + lw] = m
# warp mask into the photo
Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [DW, 0], [DW, DH], [0, DH]]), quad)
alpha = cv2.warpPerspective(canvas, Hm, (Ww, Hh), flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR)
# supersampled warp gives aliasing control: blur slightly to match photo softness
alpha = cv2.GaussianBlur(alpha, (0, 0), 0.45)
# lighting: sample the band's own luminance (light falloff) to modulate the foil
lum = img.mean(2)
band_mask = np.zeros((Hh, Ww), np.uint8); cv2.fillConvexPoly(band_mask, quad.astype(np.int32), 1)
bl = cv2.GaussianBlur(lum * band_mask, (0, 0), 40) / (cv2.GaussianBlur(band_mask.astype(np.float32), (0, 0), 40) + 1e-4)
ref = np.median(lum[band_mask > 0])
light = np.clip(bl / max(ref, 1), 0.6, 1.6)
# foil colour: brand gold #C8A46A with a soft sheen across the word
foil = np.array([200, 164, 106], np.float32)
yy, xx = np.mgrid[0:Hh, 0:Ww].astype(np.float32)
sheen = 0.92 + 0.16 * np.exp(-(((xx - (xl + (xr - xl) * 0.62)) / (bw * 0.35)) ** 2))
gain = (0.86 + 0.22 * light) * sheen
col = foil[None, None, :] * gain[..., None]
# fine grain so the foil sits in the photo
rng = np.random.default_rng(3)
col += rng.normal(0, 2.2, col.shape)
# faint deboss: dark hairline just below the letters
shadow = np.clip(np.roll(alpha, 1, axis=0) - alpha, 0, 1) * 0.35
out_img = img * (1 - shadow[..., None])
a = alpha[..., None]
out_img = out_img * (1 - a) + col * a
Image.fromarray(np.clip(out_img, 0, 255).astype(np.uint8)).save(out, quality=95)
print('band', bw, bh, 'quad', quad.tolist())
