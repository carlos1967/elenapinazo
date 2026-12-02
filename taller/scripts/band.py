import sys, numpy as np, cv2
from PIL import Image
im = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(np.float32)
x0, x1, y0, y1 = map(int, sys.argv[2:6])   # search window: columns x0..x1, rows y0..y1
lum = im.mean(2)
tops, bots, xs = [], [], []
for x in range(x0, x1, 4):
    col = lum[y0:y1, x]
    dark = col < 70
    # longest dark run
    best = (0, 0, 0); s = None
    for i, v in enumerate(np.append(dark, False)):
        if v and s is None: s = i
        if not v and s is not None:
            if i - s > best[0]: best = (i - s, s, i)
            s = None
    if best[0] > 40:
        # require bright paper above and below
        a, b = best[1], best[2]
        if col[max(0, a - 12):a].mean() > 120 and col[b:b + 12].mean() > 120:
            xs.append(x); tops.append(y0 + a); bots.append(y0 + b)
xs = np.array(xs); tops = np.array(tops); bots = np.array(bots)
print('n', len(xs), 'x range', xs.min(), xs.max())
pt = np.polyfit(xs, tops, 1); pb = np.polyfit(xs, bots, 1)
rt = tops - np.polyval(pt, xs); rb = bots - np.polyval(pb, xs)
print('top line', pt, 'resid', np.abs(rt).max(), ' bottom line', pb, 'resid', np.abs(rb).max())
