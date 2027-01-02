import sys,json,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os; os.environ.setdefault('CJKPDFOPT_THREADS','2'); os.environ.setdefault('CJKPDFOPT_CACHE',str(Path(__file__).resolve().parents[1]/'out/cache')); os.environ.setdefault('OMP_NUM_THREADS','2')
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/'src'))
import numpy as np,cv2; cv2.setNumThreads(2)
from cjkpdfopt import cli
from cjkpdfopt.flow import Device
M=json.load(open(R/'corpus/manifest.json')) if (R/'corpus/manifest.json').exists() else {}
def sheet(out,n=8):
    I=[cv2.copyMakeBorder(cv2.resize(o.img,(536,724),interpolation=cv2.INTER_AREA),3,3,3,3,cv2.BORDER_CONSTANT,value=0) for o in out[:n]]
    while len(I)<n: I.append(np.full_like(I[0],200))
    return np.vstack([np.hstack(I[:n//2]),np.hstack(I[n//2:])])
def one(a):
    split,f=a;k=f.stem;lang=M.get(k,{}).get('lang') or k.removeprefix('h_')[:2]
    t=time.time()
    try:
        dr=os.environ.get('DIRECTION','keep');w,info,out,st=cli.convert(str(f),lang,direction=dr)
        d=R/'out'/(split if dr=='keep' else split+'-'+dr);d.mkdir(parents=True,exist_ok=True);cli.save(out,d/f'{k}.pdf',Device())
        cv2.imwrite(str(d/f'{k}.png'),sheet(out))
        return k,len(w),len(out),round(time.time()-t,1),{a:(round(b,2) if isinstance(b,float) else b) for a,b in info.items()},dict(st)
    except Exception: return k,traceback.format_exc()[-700:]
if __name__=='__main__':
    split=sys.argv[1];only=sys.argv[2:]
    F=[f for f in sorted((R/'corpus'/split).glob('[!.]*.pdf')) if not only or f.stem in only]
    with ProcessPoolExecutor(3) as p:
        for r in p.map(one,[(split,f) for f in F]): print(*r,flush=True)
