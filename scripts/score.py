"""자동 채점. gt: 글꼴 PDF를 스캔처럼 처리해 실제 글자 상자와 대조. ocr: Vision으로 원본과 출력을 대조."""
import sys,json,re,unicodedata,warnings; warnings.filterwarnings('ignore')
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'scripts'); import run_suite as S
from run_suite import *
from cjkpdfopt import text as T, build, marks as K_
NS=(K_.CLOSE,K_.STOP,K_.DOT,K_.SMALL,K_.BAR)
from PIL import Image
def breaks(out):
    """출력에서 실제로 줄이 바뀐 자리의 (앞 칸, 뒤 칸)."""
    prev=None
    for o in out:
        for q in o.placed:
            if len(q)!=4: prev=None; continue
            g,x,cy,n=q
            if prev and (prev[1]!=cy) : yield prev[0],g
            prev=(g,cy)
def through(a,m,ink,l,ch=None):
    """선 m이 글자 a의 잉크를 둘로 가르는가. 구두점의 빈 반각을 지나는 것은 괜찮다."""
    if a[0] in T.NO_START or a[0] in T.NO_END or a[0] in "→…“”‘’": return False
    if not a[1]+.15*(a[3]-a[1])<m<a[3]-.15*(a[3]-a[1]): return False
    if ch is not None:                       # 이웃 글자와의 경계 가까이면 상자가 겹친 것뿐이다
        v=sorted((c for c in ch if not c[0].isspace()),key=lambda c:c[1])
        if any(abs((p[3]+q[1])/2-m)<.2*l.em for p,q in zip(v,v[1:])): return False
    z=ink[int(l.b0):int(l.b1)].any(0); p=int(a[1]+.06*(a[3]-a[1])); q=int(a[3]-.06*(a[3]-a[1])); e=int(round(m))
    return z[max(0,p):e].sum()>.08*l.em and z[e:q].sum()>.08*l.em
_I=[None,None]
def inkof(b):
    if _I[0] is not b: _I[:]=[b,build._rot(b.ink_z.get(),b.vertical)]
    return _I[1]
def gt(k,f,lang):
    w,info,out,st=cli.convert(str(f),lang,raster=True)
    if not any(x.gt for x in w): return None
    r=Counter(); by={x.index:x for x in w}
    def chars(g):
        p,i,l,c=g.src; W=by[p]; b=W.blocks[i]; X0,Y0,X1,Y1=b.crop
        if not hasattr(b,'gt'):
            b.gt=[]
            for a in W.gt:
                q=(a[1]-X0,a[2]-Y0,a[3]-X0,a[4]-Y0)
                if b.vertical:q=build.rbox(q,X1-X0)
                b.gt.append((a[0],*q))
        return [a for a in b.gt if l.b0<=(a[2]+a[4])/2<=l.b1],c
    for x in w:
        for i,b in enumerate(x.blocks):
            if b.role in('atomic','drop'):continue
            ink=inkof(b)
            for l in b.lines:
                if not l.cells: continue
                class G:src=(x.index,i,l,l.cells[0])
                ch=sorted(chars(G)[0],key=lambda a:a[1]); vis=[a for a in ch if not a[0].isspace()]
                for u in l.cells:                         # 부류: 칸에 글자가 꼭 하나일 때만 센다
                    z=[a[0] for a in vis if u.cut0<=(a[1]+a[3])/2<=u.cut1]
                    if len(z)==1:
                        kk=K_.klass(z[0]); r['kind_n']+=1
                        if kk!=u.kind: r['kind_err']+=1; r['kind_bad']+=(kk==K_.OPEN)!=(u.kind==K_.OPEN) or (kk in NS)!=(u.kind in NS)
                for u,v in zip(l.cells,l.cells[1:]):
                    r['cuts']+=1; m=v.cut0
                    r['miscut']+=any(through(a,m,ink,l,vis) for a in vis if T.is_cjk(a[0]))
                    sp=any(a[0].isspace() and u.x1-3<(a[1]+a[3])/2<v.x0+3 for a in ch)
                    if lang=='ko': r['sp_tp']+=sp and v.space; r['sp_fp']+=(not sp) and v.space; r['sp_fn']+=sp and not v.space
    for u,v in breaks(out):
        if u.src[2] is not v.src[2]: continue
        ch,c=chars(v); m=c.cut0; r['breaks']+=1
        r['brk_in_char']+=any(through(a,m,inkof(by[v.src[0]].blocks[v.src[1]]),v.src[2],ch) for a in ch if not a[0].isspace())
        L=[a for a in ch if (a[1]+a[3])/2<m and not a[0].isspace()];R=[a for a in ch if (a[1]+a[3])/2>=m]
        if L and R:
            a=max(L,key=lambda z:z[1])[0];b=min(R,key=lambda z:z[1])[0]
            r['kinsoku']+=(b in T.NO_START) or (a in T.NO_END); sp=any(z[0].isspace() and u.src[3].x1-4<(z[1]+z[3])/2<v.src[3].x0+4 for z in ch); r['latin_split']+=(not sp) and a.isalpha() and b.isalpha() and not T.is_cjk(a) and not T.is_cjk(b)
    return dict(r)
LG={'ko':['ko-KR','en-US'],'ja':['ja-JP','en-US'],'zh':['zh-Hans','zh-Hant','en-US'],'en':['en-US']}
N=lambda s:re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s))
def read(im,lang):
    from ocrmac import ocrmac
    return ocrmac.OCR(Image.fromarray(im),language_preference=LG[lang],recognition_level='accurate').recognize()
def ocr(k,f,lang):
    w,info,out,st=cli.convert(str(f),lang)
    if info['vertical']: return None
    r=Counter(); src=[]
    for x in w:
        im=np.full(x.shape,255,np.uint8)
        for b in x.blocks:
            if b.role in('drop','atomic') or not b.gray_z: continue
            X0,Y0,X1,Y1=b.crop; np.minimum(im[Y0:Y1,X0:X1],b.gray_z.get(),out=im[Y0:Y1,X0:X1])
        src+=[N(t[0]) for t in read(im,lang)]
    o=''.join(N(t[0]) for q in out for t in sorted(read(q.img,lang),key=lambda t:(-round((t[2][1]+t[2][3]/2)*28),t[2][0])))
    tri=Counter(s[i:i+3] for s in src for i in range(len(s)-2)); ot=Counter(o[i:i+3] for i in range(len(o)-2))
    a=Counter(''.join(src)); b=Counter(o)
    return dict(chars=sum(a.values()),char_recall=round(sum((a&b).values())/max(1,sum(a.values())),3),tri_recall=round(sum((tri&ot).values())/max(1,sum(tri.values())),3))
def job(a):
    mode,split,f=a;k=f.stem;lang=S.M.get(k,{}).get('lang') or k.removeprefix('h_')[:2]
    try:return mode,k,(gt if mode=='gt' else ocr)(k,f,lang)
    except Exception:return mode,k,traceback.format_exc()[-500:]
if __name__=='__main__':
    mode,split,*only=sys.argv[1:]
    F=[f for f in sorted((R/'corpus'/split).glob('[!.]*.pdf')) if not only or f.stem in only]
    with ProcessPoolExecutor(3) as p:
        T_=Counter()
        if '-v' in sys.argv: pass
        for m,k,r in p.map(job,[(mode,split,f) for f in F]):
            if r: print(m,k,r,flush=True)
            if m=='gt' and isinstance(r,dict): T_.update(r)
        if T_: print('합계',dict(T_), 'miscut %.2f%%'%(100*T_['miscut']/T_['cuts']),'글자 가운데 줄바꿈 %.2f%%'%(100*T_['brk_in_char']/T_['breaks']))
