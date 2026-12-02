import numpy as np
from PIL import Image, ImageFilter
BG = np.array([13,12,11])/255.0
def load(p): return np.asarray(Image.open(p).convert('RGB')).astype(np.float32)/255.0
def save(a,p,q=90): Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8)).save(p,quality=q,optimize=True,progressive=True)
def scurve(x, k=1.25):
    return np.clip(0.5+(x-0.5)*k,0,1)
def vignette(h,w,cx=0.5,cy=0.4,r=0.75,soft=0.55):
    yy,xx=np.mgrid[0:h,0:w]; d=np.sqrt(((xx/w-cx)/r)**2+((yy/h-cy)/(r*1.1))**2)
    return np.clip(1-(d-soft)/(1-soft),0,1)**1.6
def grain(h,w,amt=0.018,seed=3):
    rng=np.random.default_rng(seed); g=rng.normal(0,1,(h,w)).astype(np.float32)
    g=np.asarray(Image.fromarray(((g*40)+128).clip(0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))).astype(np.float32)/255-0.5
    return g[...,None]*amt*2

# Color portrait -> Noir Doré
a=load('/tmp/claude-tool-results/e80b495d-d726-5165-902e-e5996d379f6f/mcp-Google_Drive-blob-1796210398511-p2qz03-1847727d.jpg')
h,w,_=a.shape
lum=a.mean(2,keepdims=True)
a=lum+(a-lum)*0.82                       # gentle desaturation
a=np.clip((a-0.035)/(1-0.035),0,1)       # crush blacks
a=scurve(a,1.12)
hi=np.clip((lum-0.35)/0.65,0,1)           # warm highlights toward gold
a=a*(1+hi*np.array([0.05,0.015,-0.07]))
sh=np.clip((0.3-lum)/0.3,0,1)             # shadows toward warm black
a=a*(1-sh*0.25)+sh*0.25*BG
v=vignette(h,w,cx=0.52,cy=0.42,r=0.78,soft=0.5)[...,None]
a=a*v+BG*(1-v)
a=a+grain(h,w,0.012)
img=Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8)).filter(ImageFilter.UnsharpMask(radius=2,percent=55,threshold=3))
img.save('/home/claude/exp/assets/elena-artesana.jpg',quality=88,optimize=True,progressive=True)

# B&W portrait -> warm toned
b=load('/tmp/claude-tool-results/e80b495d-d726-5165-902e-e5996d379f6f/mcp-Google_Drive-blob-1796210397807-jegvc5-c11433b1.jpg')
h,w,_=b.shape
L=(b*np.array([0.3,0.59,0.11])).sum(2,keepdims=True)
L=np.clip((L-0.04)/(0.96),0,1); L=scurve(L,1.1)
hiC=np.array([241,228,203])/255.0
t=BG*(1-L)+hiC*L
v=vignette(h,w,cx=0.55,cy=0.38,r=0.8,soft=0.45)[...,None]
t=t*v+BG*(1-v)
t=t+grain(h,w,0.014,7)
save(t,'/home/claude/exp/assets/elena-manifiesto.jpg',88)
print('ok')
