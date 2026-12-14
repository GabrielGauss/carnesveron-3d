import glob, numpy as np, os
from PIL import Image
from scipy import ndimage
os.makedirs('tex',exist_ok=True)
for f in sorted(glob.glob('raw/*_0.png')):
    k=os.path.basename(f)[:-6]
    for p,suf in ((0,'a'),(1,'b')):
        a=np.asarray(Image.open(f'raw/{k}_{p}.png')).astype(np.uint8)
        cov=a[...,3]>200
        _,(iy,ix)=ndimage.distance_transform_edt(~cov,return_indices=True)
        rgb=a[...,:3][iy,ix]
        im=Image.fromarray(rgb)
        if suf=='b': im=im.resize((im.width//2,im.height//2),Image.LANCZOS)
        im.save(f'tex/{k}_{suf}.webp',quality=80 if suf=='a' else 72,method=6)
print(sum(os.path.getsize(x) for x in glob.glob('tex/*.jpg'))/1e6,'MB')
