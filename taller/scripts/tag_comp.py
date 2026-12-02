"""Hang the numbered ELENA PINAZO tag (with jump ring) on a bag photo."""
import sys, json, numpy as np, cv2
from PIL import Image, ImageDraw
sys.path.insert(0, '/home/claude/scripts')
import metal


def tag_with_ring(width, serial, ring_up=1.9, ring_w=0.62, seed=5):
    tag, box, (hcx, hcy, hr) = metal.render_tag(width=width, serial=serial, seed=seed)
    T = np.asarray(tag).astype(np.float32)
    h, w = T.shape[:2]
    # canvas with room above for the jump ring
    top_extra = int(hr * ring_up * 2.2)
    C = np.zeros((h + top_extra, w, 4), np.float32)
    C[top_extra:] = T
    hcy2 = hcy + top_extra
    # narrow ellipse ring (plane ~perpendicular to the tag) through the hole
    R = hr * ring_up            # vertical radius
    rx = R * ring_w
    th = hr * 0.38              # wire thickness
    cy = hcy2 + hr * 0.35 - R   # bottom of ring sits low inside the hole
    m = Image.new('L', (w * 2, (h + top_extra) * 2), 0); d = ImageDraw.Draw(m)
    d.ellipse([2 * (hcx - rx), 2 * (cy - R), 2 * (hcx + rx), 2 * (cy + R)], outline=255, width=int(2 * th))
    m = np.asarray(m.resize((w, h + top_extra), Image.LANCZOS)).astype(np.float32) / 255.0
    ring = np.asarray(metal.shade(m, np.zeros_like(m), (h + top_extra), bevel=th * 0.55, depth=0,
                                  env_center=0.10, brushed=False)).astype(np.float32)
    a = ring[..., 3:4] / 255.0
    C[..., :3] = C[..., :3] * (1 - a) + ring[..., :3] * a
    C[..., 3:4] = np.maximum(C[..., 3:4], ring[..., 3:4])
    ring_top = (hcx, cy - R)   # attachment point
    return C, ring_top


def composite(img, anchor, tag_h, serial, angle=0.0, gain=1.0, blur=0.0, chain_box=None, seed=5,
              shadow_on=None):
    H, W = img.shape[:2]
    width = 900
    C, (ax, ay) = tag_with_ring(width, serial, seed=seed)
    ch, cw = C.shape[:2]
    s = tag_h / ch
    # premultiply, prefilter, rotate+scale about the attachment point, translate to anchor
    a = C[..., 3:4] / 255.0
    pm = np.concatenate([C[..., :3] * a, a * 255.0], -1)
    pm = cv2.GaussianBlur(pm, (0, 0), 0.45 / s)
    M = cv2.getRotationMatrix2D((ax, ay), angle, s)
    M[0, 2] += anchor[0] - ax; M[1, 2] += anchor[1] - ay
    wp = cv2.warpAffine(pm, M, (W, H), flags=cv2.INTER_AREA)
    al = wp[..., 3] / 255.0
    rgb = wp[..., :3] / np.maximum(al[..., None], 1e-4)
    if chain_box is not None:
        x0, y0, x1, y1 = chain_box
        reg = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        lum = reg.mean(1)
        sat = reg.max(1) - reg.min(1)
        goldpx = reg[(sat > 40) & (lum > np.percentile(lum, 60))]
        hi = np.median(goldpx, 0)
        tl = rgb[al > 0.9].reshape(-1, 3); tlum = tl.mean(1)
        thi = np.median(tl[tlum > np.percentile(tlum, 40)], 0)
        rgb = rgb * (hi / np.maximum(thi, 1))[None, None, :]
    rgb = rgb * gain
    if blur > 0:
        rgb = cv2.GaussianBlur(rgb, (0, 0), blur); al = cv2.GaussianBlur(al, (0, 0), blur)
    out = img.astype(np.float32)
    if shadow_on is not None:   # soft shadow onto a nearby surface (dx, dy, sigma, strength)
        dx, dy, sg, st = shadow_on
        sh = cv2.warpAffine(al, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
        sh = cv2.GaussianBlur(sh, (0, 0), sg)
        out *= (1 - st * sh[..., None])
    rng = np.random.default_rng(seed)
    rgb += rng.normal(0, 1.5, rgb.shape)
    out = out * (1 - al[..., None]) + rgb * al[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    img = np.asarray(Image.open(sys.argv[1]).convert('RGB'))
    cfg = json.loads(sys.argv[3])
    res = composite(img, **cfg)
    Image.fromarray(res).save(sys.argv[2])
