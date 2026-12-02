import sys, numpy as np, cv2
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
quad = np.array(eval(sys.argv[3]), np.float32)
dx, dy = int(sys.argv[4]), int(sys.argv[5])
grow = int(sys.argv[6]) if len(sys.argv) > 6 else 8
img = cv2.cvtColor(np.asarray(Image.open(src).convert('RGB')), cv2.COLOR_RGB2BGR)
H, W = img.shape[:2]
mask = np.zeros((H, W), np.uint8)
cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
M = np.float32([[1, 0, dx], [0, 1, dy]])
shifted = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
ys, xs = np.where(mask > 0)
center = (int((xs.min() + xs.max()) / 2), int((ys.min() + ys.max()) / 2))
res = cv2.seamlessClone(shifted, img, mask, center, cv2.NORMAL_CLONE)
Image.fromarray(cv2.cvtColor(res, cv2.COLOR_BGR2RGB)).save(out)
