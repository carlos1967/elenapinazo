"""Place the rendered ELENA PINAZO plate onto a bag photo, in the plane of an existing plate."""
import sys, json, numpy as np, cv2
from PIL import Image
sys.path.insert(0, '/home/claude/scripts')
import metal


def warp_rgba(rgba, src_quad, dst_quad, size, ss):
    rgba = rgba.astype(np.float32)
    a = rgba[..., 3:4] / 255.0
    pm = np.concatenate([rgba[..., :3] * a, a * 255.0], -1)
    if ss > 1.5:
        pm = cv2.GaussianBlur(pm, (0, 0), 0.42 * ss)
    Hm = cv2.getPerspectiveTransform(np.float32(src_quad), np.float32(dst_quad))
    w = cv2.warpPerspective(pm, Hm, size, flags=cv2.INTER_LINEAR)
    al = w[..., 3] / 255.0
    rgb = w[..., :3] / np.maximum(al[..., None], 1e-4)
    return rgb, al


def composite(img, old_quad, rw, rh, *, offset=(0, 0), thickness=0.06, shadow=0.45,
              light_dir=(0.25, 1.0), color_src_quad=None, target_rgb=None, gain_extra=1.0, seed=1, ref=None):
    ref = img if ref is None else ref
    H, W = img.shape[:2]
    old_quad = np.float32(old_quad)
    Hp = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), old_quad)
    cx, cy = 0.5 + offset[0], 0.5 + offset[1]
    unit = np.float32([[cx - rw / 2, cy - rh / 2], [cx + rw / 2, cy - rh / 2],
                       [cx + rw / 2, cy + rh / 2], [cx - rw / 2, cy + rh / 2]])
    new_quad = cv2.perspectiveTransform(unit[None], Hp)[0]
    qw = np.linalg.norm(new_quad[1] - new_quad[0])
    ss = max(2.0, 2400 / max(qw, 1)) if qw < 1200 else 2.0
    Wr = int(qw * ss)
    aspect = rw / rh * (np.linalg.norm(old_quad[1] - old_quad[0]) / np.linalg.norm(old_quad[3] - old_quad[0]))
    plate, box = metal.render_plate(width=Wr, aspect=aspect, seed=seed)
    P = np.asarray(plate)
    x0, y0, x1, y1 = box
    src_q = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    # extend mapping to full padded image (the homography handles it)
    rgb, al = warp_rgba(P, src_q, new_quad, (W, H), ss)
    # --- colour / light match against the original plate
    cq = np.float32(color_src_quad if color_src_quad is not None else old_quad)
    m_old = np.zeros((H, W), np.uint8)
    c = cq.mean(0); shrink = c + (cq - c) * 0.7
    cv2.fillConvexPoly(m_old, shrink.astype(np.int32), 1)
    sel = m_old > 0
    ys, xs = np.where(sel)
    if target_rgb is None:
        target = ref[sel].reshape(-1, 3).mean(0)
    else:
        target = np.array(target_rgb, float)
    # plane fit of old plate luminance for the light gradient
    L = ref[sel].astype(np.float64).mean(1)
    A = np.stack([np.ones_like(xs), xs, ys], 1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, L, rcond=None)
    yy, xx = np.mgrid[0:H, 0:W]
    field = (coef[0] + coef[1] * xx + coef[2] * yy) / max(L.mean(), 1)
    field = np.clip(field, 0.75, 1.3)
    # our plate's metal mean (exclude engraving = dark pixels)
    plate_sel = (al > 0.95)
    lum = rgb.mean(2)
    metal_sel = plate_sel & (lum > np.percentile(lum[plate_sel], 35))
    ours = rgb[metal_sel].reshape(-1, 3).mean(0)
    gain = (target / np.maximum(ours, 1)) * np.asarray(gain_extra, float)
    rgb = rgb * gain[None, None, :] * field[..., None]
    # --- thickness rim and contact shadow (light from top)
    hh = np.linalg.norm(new_quad[3] - new_quad[0])
    t = max(1.0, thickness * hh)
    ldx, ldy = light_dir
    nrm = np.hypot(ldx, ldy); ldx, ldy = ldx / nrm, ldy / nrm
    Mr = np.float32([[1, 0, ldx * t], [0, 1, ldy * t]])
    rim = cv2.warpAffine(al, Mr, (W, H))
    sh = cv2.warpAffine(al, np.float32([[1, 0, ldx * t * 2.2], [0, 1, ldy * t * 2.2]]), (W, H))
    sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, hh * 0.12))
    out = img.astype(np.float32)
    out *= (1 - shadow * sh[..., None])
    rim_col = target * np.array([0.55, 0.47, 0.36])
    rim_only = np.clip(rim - al, 0, 1)
    grad = np.clip(0.75 + 0.5 * (field - 1), 0.5, 1.2)
    out = out * (1 - rim_only[..., None]) + (rim_col[None, None, :] * grad[..., None]) * rim_only[..., None]
    rng = np.random.default_rng(seed)
    rgb += rng.normal(0, 1.6, rgb.shape)
    out = out * (1 - al[..., None]) + rgb * al[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), new_quad


if __name__ == '__main__':
    cfg = json.loads(sys.argv[3])
    img = np.asarray(Image.open(sys.argv[1]).convert('RGB'))
    ref = np.asarray(Image.open(cfg.pop('color_from')).convert('RGB')) if 'color_from' in cfg else img
    old = cfg.pop('old_quad')
    # sample the original plate colour from the reference (pre-fill) image
    cq = np.float32(old); m = np.zeros(ref.shape[:2], np.uint8)
    c = cq.mean(0); cv2.fillConvexPoly(m, (c + (cq - c) * 0.7).astype(np.int32), 1)
    target = ref[m > 0].reshape(-1, 3).mean(0)
    # light-gradient also from reference
    res, nq = composite(img, old, cfg.pop('rw'), cfg.pop('rh'), target_rgb=target, ref=ref, **cfg)
    Image.fromarray(res).save(sys.argv[2])
    print('new quad', nq.round(1).tolist(), 'target', target.round(1))
