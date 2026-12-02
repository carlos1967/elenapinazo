"""Hero still for the 'identidad' section: the numbered tag hanging from a fine gold chain in a spotlight."""
import sys, numpy as np, cv2
from PIL import Image, ImageDraw
sys.path.insert(0, '/home/claude/scripts'); sys.path.insert(0, '/home/claude/work/scripts')
import metal
from tag_comp import tag_with_ring

W, H = 1200, 1500
rng = np.random.default_rng(11)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# background: warm black + golden spotlight + vignette + dust
base = np.array([13, 11, 9], np.float32)
glow = np.exp(-(((xx - 620) / 520) ** 2 + ((yy - 640) / 640) ** 2))
bg = base[None, None, :] + glow[..., None] * np.array([92, 64, 30], np.float32)
bg *= (1 - 0.35 * np.clip(((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2, 0, 1))[..., None] * 1.0
dust = np.zeros((H, W), np.float32)
for _ in range(260):
    x, y = rng.uniform(0, W), rng.uniform(0, H)
    r = rng.choice([0.6, 0.8, 1.0, 1.4, 2.2], p=[.35, .3, .2, .1, .05])
    cv2.circle(dust, (int(x * 4), int(y * 4)), int(r * 4), float(rng.uniform(0.3, 1.0)), -1, lineType=cv2.LINE_AA, shift=2)
dust = cv2.GaussianBlur(dust, (0, 0), 0.8) * (0.25 + 0.75 * glow)
bg += dust[..., None] * np.array([210, 170, 105], np.float32)
bg += rng.normal(0, 1.6, bg.shape)

# tag + jump ring
C, (ax, ay) = tag_with_ring(1100, '0001', seed=9)
tag_h = 960
s = tag_h / C.shape[0]
anchor = (610, 330)   # where the ring meets the chain
ang = 0.0


def paste_rgba(dst, rgba, M, size):
    a = rgba[..., 3:4] / 255.0
    pm = np.concatenate([rgba[..., :3] * a, a * 255.0], -1)
    sc = np.sqrt(abs(np.linalg.det(M[:, :2])))
    if sc < 0.7:
        pm = cv2.GaussianBlur(pm, (0, 0), 0.45 / sc)
    w = cv2.warpAffine(pm, M, size, flags=cv2.INTER_LINEAR)
    al = w[..., 3:4] / 255.0
    return dst * (1 - al) + w[..., :3], al[..., 0]


# chain: alternating face-on / edge-on oval links, from the ring up out of frame
links = []
L, t = 92, 14
y = anchor[1] + 6
k = 0
while y > -L:
    cx = anchor[0] + (anchor[1] - y) * np.tan(np.radians(-ang)) * -1
    ss = 3
    m = Image.new('L', (int(L * 0.8 * ss) + 8, int(L * ss) + 8), 0); d = ImageDraw.Draw(m)
    if k % 2 == 0:   # face-on
        d.ellipse([4, 4, int(L * 0.62 * ss) + 4, int(L * ss) + 4], outline=255, width=int(t * ss))
    else:            # edge-on
        d.rounded_rectangle([int(L * 0.31 * ss) - int(t * 0.55 * ss) + 4, 4, int(L * 0.31 * ss) + int(t * 0.55 * ss) + 4, int(L * ss) + 4],
                            radius=int(t * 0.55 * ss), fill=255)
    mm = np.asarray(m.resize((m.width // ss, m.height // ss), Image.LANCZOS)).astype(np.float32) / 255.0
    sh = np.asarray(metal.shade(mm, np.zeros_like(mm), mm.shape[0] * 1.6, bevel=t * 0.55, depth=0,
                                env_center=0.22 + 0.1 * (k % 2), brushed=False)).astype(np.float32)
    links.append((sh, cx, y))
    y -= L * 0.66
    k += 1
img = bg.copy()
for sh, cx, y in links[::-1]:
    h, w = sh.shape[:2]
    M = np.float32([[1, 0, cx - w * 0.39], [0, 1, y - h + 6]])
    Mr = cv2.getRotationMatrix2D((w * 0.39, h - 6), ang, 1.0); M2 = Mr.copy(); M2[0, 2] += cx - w * 0.39; M2[1, 2] += y - h + 6
    img, _ = paste_rgba(img, sh, M2, (W, H))
# soft glow behind the tag
Mt = cv2.getRotationMatrix2D((ax, ay), ang, s); Mt[0, 2] += anchor[0] - ax; Mt[1, 2] += anchor[1] - ay
ghost = cv2.warpAffine(C[..., 3], Mt, (W, H)) / 255.0
halo = cv2.GaussianBlur(ghost, (0, 0), 60)
img += halo[..., None] * np.array([34, 23, 9], np.float32)
C2 = C.copy(); C2[..., :3] *= 0.93
img, al = paste_rgba(img, C2, Mt, (W, H))
# gentle overall grade: warm highlights, deep blacks
img = np.clip(img, 0, 255)
img = 255 * ((img / 255) ** 1.04)
Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(sys.argv[1], quality=90, optimize=True, progressive=True)
print('ok')
