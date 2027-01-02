import sys,cv2,numpy as np,pymupdf
from pathlib import Path
sys.path.insert(0,'src')
from cjkpdfopt import page,layout
from concurrent.futures import ProcessPoolExecutor
C={'body':(0,160,0),'atomic':(200,0,200),'title':(220,0,0),'caption':(0,120,255),'note':(200,130,0),'drop':(150,150,150)}
def one(f):
    d=pymupdf.open(f);T=[]
    for i in (1,4):
        p=page.load(d,min(i,len(d)-1));im=p.rgb.copy()
        for n,b in enumerate(layout.detect(p)):
            x0,y0,x1,y1=map(int,b.box);cv2.rectangle(im,(x0,y0),(x1,y1),C[b.role],5)
            cv2.putText(im,f'{n}{b.label[:7]}',(x0,y0+40),0,1.5,C[b.role],4)
        s=900/im.shape[0];im=cv2.resize(im,(int(im.shape[1]*s),900),interpolation=3)
        cv2.putText(im,f'{Path(f).stem} dig={p.digital} a={p.angle:.2f}',(5,20),0,.55,(255,0,0),2);T.append(im)
    return np.hstack(T)
if __name__=='__main__':
    fs=sorted(Path('corpus/'+sys.argv[1]).glob('[!.]*.pdf'))
    with ProcessPoolExecutor(3) as p: R=list(p.map(one,fs))
    Path('out/ov').mkdir(parents=True,exist_ok=True)
    for k in range(0,len(R),3):
        row=R[k:k+3];cv2.imwrite(f'out/ov/{sys.argv[1]}_{k//3}.jpg',np.hstack(row)[:,:,::-1])
