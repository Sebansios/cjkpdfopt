"""글꼴로 만든 줄에서 부류 분류기를 익힌다. 결과: src/cjkpdfopt/marks_h.onnx, marks_v.onnx"""
import sys,glob,os,random,warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2
from PIL import ImageFont,Image,ImageDraw
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from cjkpdfopt import marks as M,text as T
SKIP='Hannotate Hanzipen Xingkai Wawa LingWai Weibei Libian Baoli AquaKana Thin W0 W9 Black Heavy Hv'.split()
def table(enc,a,b):
    o=[]
    for i in range(a,b):
        for j in range(0xA1,0xFF):
            try:o.append(bytes([i,j]).decode(enc))
            except Exception:pass
    return o
JA=table('euc_jp',0xB0,0xD0);ZH=table('gb2312',0xB0,0xD8);TW=table('big5',0xA4,0xC6);KO=table('euc_kr',0xB0,0xC9)
KANA=[chr(c) for c in range(0x3042,0x30F5) if chr(c).isalpha() and M.klass(chr(c))==M.OTHER]
HARD=list('一二三へヘつつくしいりり川小心八人入ハニミ口ロ工エ个卜トノメ了丁一一十')
LAT=list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789ilIj1')
def fonts():
    D=['/System/Library/Fonts','/System/Library/Fonts/Supplemental','/Library/Fonts',os.path.expanduser('~/Library/Fonts')]+glob.glob('/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData')
    out={}
    for f in sorted(g for d in D for g in glob.glob(d+'/*.[tTo][tT][cCfF]')):
        for i in range(12):
            try:F=ImageFont.truetype(f,40,index=i)
            except Exception:break
            n=' '.join(F.getname())
            if n in out or n[0]=='.' or any(s in f or s in n for s in SKIP):continue
            try:
                miss=bytes(F.getmask('\U000F1234'));has=lambda c:F.getmask(c).getbbox() is not None and bytes(F.getmask(c))!=miss
                if all(map(has,'一「。')):out[n]=(f,i,has('国'),has('가'),has('あ'),has('國'),'TC' in n or 'HK' in n or 'LiSong' in n or 'LiHei' in n or 'Ming' in n)
            except Exception:pass
    return out
def one(a):
    (f,fi,sc,ko,ja,tc,tw),v,seed,N=a;rnd=random.Random(seed);nr=np.random.default_rng(seed);X=[];Y=[]
    warnings.filterwarnings('ignore')
    pools=[p for p,ok in ((JA+KANA*20,ja and tc),(ZH,sc),(TW,tc),(KO*3,ko and not v)) if ok] or [HARD]
    while len(Y)<N:
        em=rnd.choice([22,26,30,36,44,56,70]);F=ImageFont.truetype(f,em,index=fi);pool=rnd.choice(pools);n=26;seq=[]
        miss=bytes(F.getmask('\U000F1234'))
        while len(seq)<n:
            r=rnd.random()
            if r<.30:
                k=rnd.choice([1,1,2,2,3,3,3,4,5,6]);c=rnd.choice(M.SETS[k]);
                if v and c in '<>“”‘’!?,.;:«»–':continue
                if k==5 and pool is KO:continue
                seq.append(c)
            elif r<.34 and pool is not KO:seq+=list(rnd.choice(['（『','「『','』（','」（「','』」','』）','」）','」、「','』、『','）。','」。','」（『','』）、','）、','二、','三〇','二一','一二','十二','二十二','一一']))
            elif r<.41:seq+=[rnd.choice(LAT) for _ in range(rnd.randint(1,6))]
            elif r<.46:seq.append(rnd.choice(HARD))
            elif r<.68 and ja and pool is not KO:seq.append(rnd.choice(KANA+list('にのはけたなにのてでをとが')*2))
            else:seq.append(rnd.choice(pool))
        H=int(em*2);W=int(em*1.9*len(seq));im=Image.new('L',(W,H),0);d=ImageDraw.Draw(im);x=em;track=rnd.choice([0,0,.03,.08,.15])*em
        asc=F.getbbox('国' if sc else '國' if tc else '가')
        cy=(asc[1]+asc[3])/2;y0=H/2-cy;can=np.zeros((H,W),np.uint8);last=0;cells=[];sq=rnd.random()<.5;lie=ja and not tw and rnd.random()<.5     # 일본어 세로쓰기는 쌍점을 눕힌다
        for c in seq:
            m=F.getmask(c)
            if m.getbbox() is None or bytes(m)==miss:continue
            k=M.klass(c);adv=F.getlength(c)
            if v and k in(0,3,4,5) and not (c in '：；' and lie):
                t=Image.new('L',(em*2,em*2),0);dx=dy=0
                if c in '、。，．' and not tw:dx,dy=.6*em,-.6*em
                elif k==5 and c not in 'ゝゞヽヾ':dx,dy=.11*em,-.11*em
                ImageDraw.Draw(t).text((em/2+dx,em-cy+dy),c,font=F,fill=255);g=np.rot90(np.array(t),1);adv=em
                xs=np.flatnonzero(g.any(0));ys=np.flatnonzero(g.any(1));g=g[ys[0]:ys[-1]+1,xs[0]:xs[-1]+1];lx=xs[0]-em/2;ty=H/2-em+ys[0]
            else:
                bb=F.getbbox(c);t=Image.new('L',(bb[2]-bb[0]+4,bb[3]-bb[1]+4),0);ImageDraw.Draw(t).text((2-bb[0],2-bb[1]),c,font=F,fill=255);g=np.array(t);lx=bb[0]-2
                ty=y0+bb[1]-2
                if v:ty+=rnd.uniform(-.1,.1)*em
            if v and k in(1,2) and rnd.random()<.5:                     # 활판 괄호는 납작하거나 짧다
                z=np.argwhere(g>60);t0,l0=z.min(0);b0,r0=z.max(0)+1;core=g[t0:b0,l0:r0];fx,fy=rnd.uniform(.5,1.1),rnd.uniform(.5,1.12)
                nw,nh=max(2,int(core.shape[1]*fx)),max(3,int(core.shape[0]*fy));oh=b0-t0;ow=r0-l0
                g=cv2.resize(core,(nw,nh),interpolation=cv2.INTER_AREA)
                lx+=l0+(ow-nw)*(1 if k==1 else 0);ty+=t0+((oh-nh)*rnd.choice([.5,.5,0,1]))
            if sq and k in(1,2,3,4) and adv>.8*em and (not tw or k<3):
                if k==1:lx-=.5*em*(lx>.3*em)
                adv*=.5 if k!=4 else 1
            px=int(round(x+lx));ty=int(round(ty));h,w=g.shape
            if px<0 or ty<0 or ty+h>H or px+w>W:continue
            can[ty:ty+h,px:px+w]=np.maximum(can[ty:ty+h,px:px+w],g);nz=np.flatnonzero((g>90).any(0))
            if len(nz):cells.append((px+nz[0],px+nz[-1]+1,k))
            x+=adv+track+(rnd.choice([0,0,.3])*em if k==7 or pool is KO else 0)
        if rnd.random()<.6:can=cv2.GaussianBlur(can,(0,0),rnd.uniform(.4,em/28))
        b=(can>rnd.choice([70,100,128,160]))
        if rnd.random()<.3:b^=nr.random(b.shape)<.002
        b=b.astype(np.uint8);r=np.flatnonzero(b.sum(1)>1);
        if not len(r):continue
        band=b[r[0]:r[-1]+1];e=em*rnd.uniform(.86,1.16);ref=H/2-r[0]+rnd.gauss(0,.045)*em
        at=T.runs(band.any(0));n=len(at);true={}
        for p,q,k in cells:
            z=[i for i,(u,w) in enumerate(at) if u<q and w>p]
            if z and at[z[0]][0]>=p-2 and at[z[-1]][1]<=q+2:true[(z[0],z[-1]+1)]=k
        for i in range(n):
            for j in range(i+1,min(n,i+7)+1):
                if j-i>1 and at[j-1][1]-at[i][0]>1.2*e:break
                k=true.get((i,j),M.BAD)
                if k==M.BAD and rnd.random()<.45:continue
                if k==M.LATIN and rnd.random()<.4:continue
                gl=(at[i][0]-at[i-1][1])/e if i else rnd.choice([0,.3]);gr=(at[j][0]-at[j-1][1])/e if j<n else .5
                X.append(M.feature(band,ref,e,at[i][0],at[j-1][1],gl,gr));Y.append(k)
    return np.array(X,np.uint8),np.array(Y,np.int8)
if __name__=='__main__':
    REAL=next((a for a in sys.argv[1:] if a.endswith('.npz')),None);OUT=Path(os.environ.get('OUT',R/'src/cjkpdfopt'));ARG=[a for a in sys.argv[1:] if a in('v','h')]
    F=fonts();print(len(F),'글꼴',flush=True);K=sorted(F);random.Random(1).shuffle(K);te=set(K[:len(K)//8]);out={}
    for v in([False,True] if not ARG else [ARG[0]=='v']):
        ks=[k for k in K if not v or F[k][4] or F[k][2]]
        with ProcessPoolExecutor(2) as p:D=list(p.map(one,[(F[k],v,s*1000+j,1300) for s in (0,) for j,k in enumerate(ks)]))
        T=[k in te for k in ks]
        X=np.concatenate([d[0] for d,t in zip(D,T) if not t]);Y=np.concatenate([d[1] for d,t in zip(D,T) if not t])
        P=np.concatenate([d[0] for d,t in zip(D,T) if t]);Q=np.concatenate([d[1] for d,t in zip(D,T) if t]);del D
        if REAL:                                                # 글자 정보가 있는 문서에서 모은 표본. 문서 다섯에 하나는 시험에만 쓴다
            z=np.load(REAL);m=z['V']==v;rx,ry,rd=z['X'][m],z['Y'][m],z['D'][m];t=rd%5==0;print('실제 표본',(~t).sum(),t.sum(),flush=True)
            RP,RQ=rx[t],ry[t].astype(np.int64);k=max(1,min(4,round(.5*len(Y)/max(1,(~t).sum()))));X=np.concatenate([X]+[rx[~t]]*k);Y=np.concatenate([Y]+[ry[~t]]*k)
        import torch,torch.nn as nn;torch.manual_seed(0);torch.set_num_threads(3);dev='mps' if torch.backends.mps.is_available() else 'cpu'
        c=lambda a,b,s=1:nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
        n=nn.Sequential(c(2,20,2),c(20,40),c(40,56,2),c(56,64),nn.Flatten(),nn.Dropout(.2),nn.Linear(64*7*12,96),nn.ReLU(),nn.Linear(96,9)).to(dev)
        E=5;B=512;opt=torch.optim.AdamW(n.parameters(),2e-3,weight_decay=1e-2);steps=E*(len(Y)//B);sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=steps+1);r=np.random.default_rng(0);y=Y.astype(np.int64)
        for e in range(E):
            o=r.permutation(len(Y));tl=0
            for i in range(0,len(Y)-B+1,B):
                j=o[i:i+B];l=nn.functional.cross_entropy(n(torch.from_numpy(M.unpack(X[j])).to(dev)),torch.from_numpy(y[j]).to(dev),label_smoothing=.03);opt.zero_grad();l.backward();opt.step();sch.step()
            print('   ',e,round(l.item(),3),flush=True)
        n=n.eval().cpu()
        def test(net,P,Q,name):
            z=np.concatenate([net(M.unpack(P[i:i+4096])).argmax(1) for i in range(0,len(Q),4096)]);print('세로' if v else '가로',name,len(Q),'정확도',round((z==Q).mean(),4))
            print('  ',' '.join(f'{M.NAMES[c]} {(z[Q==c]==c).mean():.3f}/{(Q[z==c]==c).mean():.3f}' for c in range(9) if (Q==c).any() and (z==c).any()),flush=True)
        def new(x):
            with torch.no_grad():return n(torch.from_numpy(x)).numpy()
        old=lambda x:M._net(v).run(None,{'x':x})[0]
        for net,w in((old,'지금 모형'),(new,'새 모형')):
            test(net,P,Q,w+', 안 본 글꼴')
            if REAL and len(RQ):test(net,RP,RQ,w+', 안 본 문서')
        f=OUT/f'marks_{"v" if v else "h"}.onnx'
        torch.onnx.export(n,torch.zeros(2,2,M.CH,M.CW),str(f),input_names=['x'],output_names=['y'],dynamic_axes={'x':{0:'n'},'y':{0:'n'}},dynamo=False)
