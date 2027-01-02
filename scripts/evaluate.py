"""정답을 아는 문서로 채점한다.

python scripts/evaluate.py cases|dev|holdout|... [-d horizontal] [-j 4] [-o 결과.json] [이름 일부 ...]
cases는 scripts/make_cases.py가 만든 조판 요소 시험이고, 나머지는 corpus 아래의 폴더다. 글자 정보가 있는 PDF를 스캔처럼 처리한 뒤 실제 글자와 대조한다."""
import os,sys,json,time,traceback,warnings,argparse; warnings.filterwarnings('ignore')
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R/'src'),str(R/'scripts')]
os.environ.setdefault('CJKPDFOPT_CACHE',str(R/'out/cache')); os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('CJKPDFOPT_THREADS','2'); os.environ.setdefault('CJKPDFOPT_DEVICE','cpu')
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import numpy as np,cv2,pymupdf; cv2.setNumThreads(1); pymupdf.TOOLS.mupdf_display_errors(False)
from cjkpdfopt import cli,build,marks as M,text as T,page as P
from cjkpdfopt.flow import Device
NS=(M.CLOSE,M.STOP,M.DOT,M.SMALL,M.BAR); PUN=(M.CLOSE,M.STOP,M.OPEN,M.DOT)
def boxes(w,b):
    """쪽의 정답 글자를 영역 글틀 좌표로 옮긴다."""
    if not hasattr(b,'_gt'):
        X0,Y0,X1,Y1=b.crop; b._gt=[]
        for a in w.gt or ():
            if a[0].isspace(): continue
            q=(a[1]-X0,a[2]-Y0,a[3]-X0,a[4]-Y0); b._gt.append((a[0],*(build.rbox(q,X1-X0) if b.vertical else q)))
        s=[max(a[3]-a[1],a[4]-a[2]) for a in b._gt if 0<=(a[2]+a[4])/2<(X1-X0 if b.vertical else Y1-Y0)]; b._sz=float(np.percentile(s,85)) if s else 0
    return b._gt
def garbled(t):
    """PDF에 든 글자 정보가 깨졌는가. 제어 문자나 이 언어들에 나올 수 없는 문자가 많으면 정답으로 쓸 수 없다."""
    t=[ord(c) for c in t if c not in' \n\r\t\u3000\xa0\xad']; return bool(t) and sum(c<32 or 127<=c<160 or 0x250<=c<0x400 or 0x530<=c<0x1100 or 0x1200<=c<0x1e00 or c==0xfffd for c in t)>.06*len(t)
def truth(f,w):
    """엔진이 스캔으로 본 쪽도 PDF의 글자를 정답으로 쓴다."""
    d=pymupdf.open(f)
    for x in w:
        if x.gt: continue
        p=d[x.index]; z=x.shape[1]/p.rect.width; x.gt=[(c['c'],*(v*z for v in c['bbox'])) for b in p.get_text('rawdict')['blocks'] for l in b.get('lines',()) for s in l['spans'] for c in s['chars'] if s.get('alpha',255)]
    if garbled(''.join(a[0] for x in w for a in x.gt or ())):
        for x in w: x.gt=[]
def lcs(a,b):
    p=[0]*(len(b)+1)
    for x in a:
        q=[0]
        for j,y in enumerate(b): q.append(p[j]+1 if x==y else max(p[j+1],q[j]))
        p=q
    return p[-1]
def at(a):
    """글자가 놓인 자리. 전각 부호는 칸의 한쪽에 치우쳐 있다."""
    k=M.klass(a[0]); t=.33 if k in(M.STOP,M.CLOSE) else .67 if k==M.OPEN else .5; return a[1]+(a[3]-a[1])*t
def evaluate(f,lang,direction,deco=None):
    t0=time.time(); w,info,out,st=cli.convert(str(f),lang,raster=True,direction=direction); r=Counter(); truth(f,w); by={x.index:x for x in w}; dev=Device()
    r['px_text']=st['px_text']; r['px_lost']=st['px_lost']; r['px_rule']=st['px_rule']; r['pages']=len(w)
    if not any(x.gt for x in w): return dict(r),{}
    seq=[]; S=[]; ends=[]; prev=None
    for o in out:
        for q in o.placed:
            if len(q)!=4: prev=None; continue
            g,x,cy,n=q; W=by[g.src[0]]; b=W.blocks[g.src[1]]; l,c=g.src[2],g.src[3]; B=boxes(W,b)
            if not hasattr(l,'_gt'): l._gt=sorted((a for a in B if l.b0<=(a[2]+a[4])/2<=l.b1),key=lambda a:a[1]); l._base=[a for a in l._gt if max(a[3]-a[1],a[4]-a[2])>.62*b._sz or M.klass(a[0]) in PUN and min(a[3]-a[1],a[4]-a[2])>.15*b._sz]
            z=[a for a in l._base if c.cut0<=at(a)<c.cut1]; s=''.join(a[0] for a in z); seq.append(s); S.append((g,s,l,c,b,cy,z,n))
    # 글자를 가르지 않았는가, 부류를 맞혔는가, 줄바꿈이 옳은가
    import score
    for W in w:
        for b in W.blocks:
            if b.role in('atomic','drop') or not b.lines: continue
            boxes(W,b); ink=score.inkof(b)
            for l in b.lines:
                if not hasattr(l,'_base'): continue
                for u,v in zip(l.cells,l.cells[1:]):
                    r['cuts']+=1; r['miscut']+=any(score.through(a,v.cut0,ink,l,l._base) for a in l._base if T.is_cjk(a[0]))
                    if lang=='ko':
                        sp=any(a[0].isspace() for a in ()) ; 
    for g,s,l,c,b,cy,z,_ in S:
        if direction=='horizontal' and b.vertical: r['cell_n']+=1; r['tall']+=g.img.shape[0]>2*dev.em      # 눕지 않고 선 옆줄
        if len(s)==1:
            k=M.klass(s); r['kind_n']+=1; r['kind_bad']+=(k==M.OPEN)!=(c.kind==M.OPEN) or (k in NS)!=(c.kind in NS)
            if direction=='horizontal' and b.vertical and s in'：；！—…ー':
                y,x=np.nonzero(g.img<150)
                if len(y): a=np.ptp(y)+1; d=np.ptp(x)+1; r['turn_n']+=1; r['turn_bad']+=int((a<1.2*d) if s in'：；！' else (d<1.2*a))
    G=defaultdict(list); J=[]
    for (g,s,l,c,b,cy,z,_),(g2,s2,l2,c2,b2,cy2,z2,n2) in zip(S,S[1:]):
        if not s or not s2: continue
        ka,kb=M.klass(s[-1]),M.klass(s2[0])
        if cy!=cy2 and n2:                                 # 문단의 첫 줄은 고른 줄바꿈이 아니다
            r['breaks']+=1; r['kinsoku']+=(s2[0] in T.NO_START) or (s[-1] in T.NO_END)
            if l is l2 and s[-1].isalpha() and s2[0].isalpha() and M.klass(s[-1])==M.klass(s2[0])==M.LATIN: r['word_split']+=int(z2[0][1]-z[-1][3]<.1*l.em)
            if l is l2: r['brk_in_char']+=any(score.through(a,c2.cut0,score.inkof(b2),l2,l2._base) for a in l2._base)
        if M.LATIN in(ka,kb) or g2.space or (cy!=cy2 and not g2.gap): continue
        key=(ka in(M.STOP,M.CLOSE) and ka or M.OTHER if ka!=M.OPEN else ka,kb if kb in(M.STOP,M.CLOSE,M.OPEN) else M.OTHER); v=g2.gap/dev.em+(ka==M.OTHER)*(c.x1-c.x0)/2/l.em+(kb==M.OTHER)*(c2.x1-c2.x0)/2/l2.em       # 글자는 폭이 저마다 달라 가운데끼리, 부호는 가장자리에서 잰다
        if l is l2: G[key].append(v)
        else: J.append((key,v,s+s2))
    for key,v,t in J:
        if len(G[key])<4: continue
        e=float(np.median(G[key])); p=key[0] in PUN or key[1] in PUN; n='punct' if p else 'plain'; r[f'join_{n}_n']+=1; r[f'join_{n}_bad']+=abs(v-e)>(.2 if p else .1)
    res={}
    O=''.join(seq)
    if deco is None:                                   # 실제 문서: 쪽 안의 글자 순서와 세 글자 묶음으로 견준다
        tr=Counter(); 
        for W in w:
            pic=[b.box for b in W.blocks if b.role in('atomic','drop') and b.label!='strip']                # 그림으로 남기는 표와 일부러 뺀 쪽 번호의 글자는 세지 않는다
            t=''.join(a[0] for a in W.gt if not a[0].isspace() and not any(x0<=(a[1]+a[3])/2<=x1 and y0<=(a[2]+a[4])/2<=y1 for x0,y0,x1,y1 in pic)); tr.update(t[i:i+3] for i in range(len(t)-2))
        ot=Counter(O[i:i+3] for i in range(len(O)-2)); r['tri_n']=sum(tr.values()); r['tri_hit']=sum((tr&ot).values())
    else:
        W=w[0]; sz=np.percentile([max(a[3]-a[1],a[4]-a[2]) for a in W.gt],85); t=''.join(a[0] for a in W.gt if max(a[3]-a[1],a[4]-a[2])>.62*sz and not a[0].isspace()); res['order']=2*lcs(t,O)/max(1,len(t)+len(O))
        H,Wd=W.shape; im=[]
        for q in(f,deco):
            d=pymupdf.open(q)[0]; z=Wd/d.rect.width; p=d.get_pixmap(matrix=pymupdf.Matrix(z,z),colorspace=pymupdf.csGRAY); im.append(np.frombuffer(p.samples,np.uint8).reshape(p.h,p.stride)[:H,:Wd])
        h,v_=min(a.shape[0] for a in im),min(a.shape[1] for a in im); D=(im[0][:h,:v_]<140)&(im[1][:h,:v_]>200); ys,xs=np.nonzero(D); r['deco_px']=len(ys)
        if len(ys)>50:
            idx=np.linspace(0,len(ys)-1,600).astype(int); own={id(x[3]) for x in S}; V=info['vertical']; n=ok=wrong=0
            side=Path(f).stem.rsplit('_',1)[-1]; side=side if side in'ab' else ''
            base=[a for a in W.gt if max(a[3]-a[1],a[4]-a[2])>.62*sz and not a[0].isspace()]; A=np.array([[a[1],a[2],a[3],a[4]] for a in base])
            for i in idx:
                x,y=xs[i],ys[i]; n+=1
                if V: along=(A[:,1]-.3*sz<=y)&(y<=A[:,3]+.3*sz); d=x-(A[:,0]+A[:,2])/2; d=np.where((d>0) if side!='b' else (d<0),abs(d),1e9) if side else abs(d)
                else: along=(A[:,0]-.3*sz<=x)&(x<=A[:,2]+.3*sz); d=(A[:,1]+A[:,3])/2-y; d=np.where((d>0) if side!='b' else (d<0),abs(d),1e9) if side else abs(d)
                m=np.where(along,d,1e9); near=np.flatnonzero(m<m.min()+.35*sz)
                hit=False; got=False
                for b in W.blocks:
                    if b.role=='drop' or b.gray_z is None: continue
                    X0,Y0,X1,Y1=b.crop
                    if not(X0<=x<X1 and Y0<=y<Y1): continue
                    if not hasattr(b,'_ink'): b._ink=build._rot(b.ink_z.get() if b.ink_z else b.gray_z.get()<150,b.vertical)
                    u,k=x-X0,y-Y0
                    if b.vertical: u,k=k,(X1-X0)-1-u
                    k=min(k,b._ink.shape[0]-1); u=min(u,b._ink.shape[1]-1)
                    if not b._ink[max(0,k-1):k+2,max(0,u-1):u+2].any(): continue
                    if b.role=='atomic': got=True; continue
                    for l in b.lines:
                        for c in l.cells:
                            yy=c.box[:2] if c.box else (l.y0,l.y1)
                            if yy[0]<=k<yy[1] and c.cut0<=u<c.cut1 and id(c) in own:
                                got=True
                                for j in near:
                                    q=(A[j][0]-X0,A[j][1]-Y0,A[j][2]-X0,A[j][3]-Y0); q=build.rbox(q,X1-X0) if b.vertical else q
                                    if l.b0<=(q[1]+q[3])/2<=l.b1 and min(abs(u-q[0]),abs(u-q[2]))<1.2*sz or (c.box and q[0]-sz<u<q[2]+sz): hit=True
                ok+=hit; wrong+=got and not hit
            res['attach']=ok/n; res['astray']=wrong/n; res['gone']=1-(ok+wrong)/n
    r['sec']=round(time.time()-t0,1); return dict(r),res
def job(a):
    k,f,l,d,deco=a
    try: return k,*evaluate(f,l,d,deco)
    except Exception: return k,{'error':1},{'trace':traceback.format_exc()[-600:]}
def total(rows):
    C=Counter()
    for _,c,_ in rows: C.update({k:v for k,v in c.items() if isinstance(v,(int,float))})
    q=lambda a,b:100*C[a]/C[b] if C[b] else float('nan')
    s={'빠진 글자 화소(백만분율)':1e6*C['px_lost']/max(1,C['px_text']),'글자 갈라짐 %':q('miscut','cuts'),'구두점 분류 오류 %':q('kind_bad','kind_n'),'금칙 위반 %':q('kinsoku','breaks'),'글자 안 줄바꿈 %':q('brk_in_char','breaks'),'로마자 낱말 안 줄바꿈 %':q('word_split','breaks'),
       '이은 자리 구두점 간격 오류 %':q('join_punct_bad','join_punct_n'),'이은 자리 글자 간격 오류 %':q('join_plain_bad','join_plain_n'),'가로 전환 부호 방향 오류 %':q('turn_bad','turn_n'),'가로 전환에서 글자를 뚫고 선 줄 %':q('tall','cell_n'),'세 글자 재현 %':q('tri_hit','tri_n'),'오류로 멈춘 문서':C['error']}
    for k in('order','attach','astray','gone'):
        v=[x[k] for _,_,x in rows if k in x]
        if v: s[{'order':'글자 순서 %','attach':'꾸밈이 제 글자에 붙음 %','astray':'꾸밈이 딴 글자에 붙음 %','gone':'꾸밈이 사라짐 %'}[k]]=100*float(np.mean(v))
    return s,C
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('split'); a.add_argument('only',nargs='*'); a.add_argument('-d',default='keep'); a.add_argument('-j',type=int,default=4); a.add_argument('-o'); x=a.parse_args()
    if x.split=='cases':
        K=json.loads((R/'corpus/cases/cases.json').read_text()); J=[(k,R/f'corpus/cases/on/{k}.pdf',{'tw':'zh','cn':'zh'}.get(v['lang'],v['lang']),x.d,R/f'corpus/cases/off/{k}.pdf') for k,v in K.items() if x.d=='keep' or v['vertical']]
    else:
        m=json.loads((R/'corpus/manifest.json').read_text()); lg=lambda f:{'han':'zh','zhs':'zh'}.get(m.get(f.stem,{}).get('lang'),m.get(f.stem,{}).get('lang'))
        J=[(f.stem,f,lg(f),x.d,None) for s in x.split.split(',') for f in sorted((R/'corpus'/s).glob('[!.]*.pdf')) if (x.only and any(o in f.stem for o in x.only)) or m.get(f.stem,{}).get('gt',sum(m.get(f.stem,{}).get('chars',[0]))>300)]
    if x.only: J=[j for j in J if any(o in j[0] for o in x.only)]
    rows=[]
    with ProcessPoolExecutor(x.j) as e:
        for q in e.map(job,J): rows.append(q)
    if x.o: Path(x.o).write_text(json.dumps(rows,ensure_ascii=False,default=float))
    s,C=total(rows); print(len(rows),'문서',C['pages'],'쪽'); [print(f'  {k}: {v:.2f}') for k,v in s.items() if v==v]
    for k,c,z in rows:
        if 'trace' in z: print(k,z['trace'])
