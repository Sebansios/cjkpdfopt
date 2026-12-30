import sys,random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2
from PIL import ImageFont
sys.path.insert(0,str(Path(__file__).parent))
import train_marks as A
from cjkpdfopt import orient as O
SYM=set('一二三十口日田中王工土大小由申甲ㅁ田回目米井亜亞非北')
def one(a):
    (f,fi,sc,ko,ja,tc,tw),seed,n=a;r=random.Random(seed);X=[];Y=[]
    P=[c for p,ok in((A.JA+A.KANA*12,ja and tc),(A.ZH,sc),(A.TW,tc),(A.KO*2,ko)) if ok for c in p]
    while len(X)<n:
        c=r.choice(P)
        if c in SYM:continue
        F=ImageFont.truetype(f,r.choice([24,32,48]),index=fi);m=F.getmask(c);b=m.getbbox()
        if b is None:continue
        g=np.array(m,np.float32).reshape(m.size[1],m.size[0])[b[1]:b[3],b[0]:b[2]]/255
        if r.random()<.6:g=cv2.GaussianBlur(g,(0,0),r.uniform(.3,1.1))
        g=(g>r.choice([.3,.45,.6])).astype(np.float32)
        if g.sum()<20:continue
        k=r.randrange(4);X.append((O.glyph(np.rot90(g,-k).copy())*255).astype(np.uint8));Y.append(k)       # k번 반시계로 돌리면 바로 선다
    return np.array(X),np.array(Y)
if __name__=='__main__':
    import torch,torch.nn as nn
    F=A.fonts();K=sorted(F);random.Random(1).shuffle(K);te=set(K[:len(K)//8])
    with ProcessPoolExecutor(4) as p:D=list(p.map(one,[(F[k],j,900) for j,k in enumerate(K)]))
    c=lambda f,i:np.concatenate([d[i] for d,k in zip(D,K) if (k in te)==f]);X,Y,P,Q=c(False,0),c(False,1),c(True,0),c(True,1)
    b=lambda i,o:nn.Sequential(nn.Conv2d(i,o,3,2,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())
    torch.manual_seed(0);n=nn.Sequential(b(1,24),b(24,48),b(48,72),nn.Flatten(),nn.Dropout(.2),nn.Linear(72*16,64),nn.ReLU(),nn.Linear(64,4)).to('mps');o=torch.optim.AdamW(n.parameters(),2e-3);r=np.random.default_rng(0)
    for e in range(4):
        z=r.permutation(len(Y))
        for i in range(0,len(Y)-511,512):
            j=z[i:i+512];l=nn.functional.cross_entropy(n(torch.from_numpy(X[j][:,None].astype(np.float32)/255).to('mps')),torch.from_numpy(Y[j].astype(np.int64)).to('mps'),label_smoothing=.03);o.zero_grad();l.backward();o.step()
        print(e,round(l.item(),3),flush=True)
    n=n.eval().cpu()
    with torch.no_grad():q=n(torch.from_numpy(P[:,None].astype(np.float32)/255)).argmax(1).numpy()
    print('안 본 글꼴 글자 하나 정확도',(q==Q).mean())
    torch.onnx.export(n,torch.zeros(2,1,32,32),str(A.R/'src/cjkpdfopt/orient.onnx'),input_names=['x'],output_names=['y'],dynamic_axes={'x':{0:'n'},'y':{0:'n'}},dynamo=False)
