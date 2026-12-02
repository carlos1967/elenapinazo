import sys, numpy as np
from PIL import Image
import potrace

src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert('L')
a = np.array(im).astype(float)
mask = a > 110  # gold letters are bright on black
ys, xs = np.where(mask)
pad = 4
y0, y1, x0, x1 = ys.min()-pad, ys.max()+pad, xs.min()-pad, xs.max()+pad
crop = Image.fromarray(a[y0:y1, x0:x1].astype('uint8'))
# upscale for smoother tracing
scale = 3
crop = crop.resize((crop.width*scale, crop.height*scale), Image.LANCZOS)
m = np.array(crop) > 110
bm = potrace.Bitmap(~m)
plist = bm.trace(turdsize=20, alphamax=1.0, opticurve=True, opttolerance=0.2)
parts = []
for curve in plist:
    sp = curve.start_point
    d = [f"M{sp.x:.1f},{sp.y:.1f}"]
    for seg in curve.segments:
        if seg.is_corner:
            d.append(f"L{seg.c.x:.1f},{seg.c.y:.1f}L{seg.end_point.x:.1f},{seg.end_point.y:.1f}")
        else:
            d.append(f"C{seg.c1.x:.1f},{seg.c1.y:.1f} {seg.c2.x:.1f},{seg.c2.y:.1f} {seg.end_point.x:.1f},{seg.end_point.y:.1f}")
    d.append("Z")
    parts.append("".join(d))
w, h = crop.width, crop.height
svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" fill="currentColor" fill-rule="evenodd"><title>ELENA PINAZO</title><path d="{" ".join(parts)}"/></svg>'
open(out, 'w').write(svg)
print(w, h, len(plist), len(svg))
