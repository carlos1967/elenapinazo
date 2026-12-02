import sys
from rembg import remove, new_session
from PIL import Image
model = sys.argv[1]
sess = new_session(model)
for src, dst in zip(sys.argv[2::2], sys.argv[3::2]):
    im = Image.open(src).convert('RGB')
    out = remove(im, session=sess, alpha_matting=False)
    out.save(dst)
    print('ok', dst, out.size)
