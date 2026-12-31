"""영역과 읽기 순서. PP-DocLayoutV4가 정하고, 남은 잉크만 기하로 거둔다."""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import os, sys, time, cv2, numpy as np

LABELS = ['abstract','algorithm','aside_text','chart','content','display_formula','doc_title','figure_title','footer','footer_image','footnote','formula_number','header','header_image','image','inline_formula','number','paragraph_title','reference','reference_content','seal','table','text','vertical_text','vision_footnote']
ROLE = {**{k: 'body' for k in ('abstract','content','reference','reference_content','text','vertical_text','aside_text')},
        'algorithm': 'atomic', 'chart': 'atomic', 'image': 'atomic', 'table': 'atomic', 'seal': 'atomic', 'display_formula': 'atomic', 'formula_number': 'atomic',
        'doc_title': 'title', 'paragraph_title': 'title', 'figure_title': 'caption', 'vision_footnote': 'caption', 'footnote': 'note',
        'footer': 'drop', 'footer_image': 'drop', 'header': 'drop', 'header_image': 'drop', 'number': 'drop'}

@dataclass
class Block:
    label: str
    role: str
    score: float
    box: tuple            # x0,y0,x1,y1
    lines: list = field(default_factory=list)
    vertical: bool = False
    em: float = 0.0
    origin: str = 'model'

DEVICES = ('auto', 'gpu', 'cpu')

def _open(gpu):
    """모형을 연다. GPU는 WebGPU 실행기(onnxruntime-ep-webgpu)로 부르고, 없으면 예외를 낸다."""
    import onnxruntime as ort
    from . import model
    so = ort.SessionOptions(); so.log_severity_level = 3
    if not gpu:
        so.add_session_config_entry('session.intra_op.allow_spinning', '0')      # 여러 쪽을 나란히 읽을 때 헛돌지 않게
        so.intra_op_num_threads = int(os.environ.get('CJKPDFOPT_THREADS', '2'))
        return ort.InferenceSession(str(model.path()), so, providers=['CPUExecutionProvider'])
    so.add_provider_for_devices([_adapter()], {})
    return ort.InferenceSession(str(model.path()), so)

@lru_cache(1)
def _adapter():
    import onnxruntime as ort, onnxruntime_ep_webgpu as w
    ort.set_default_logger_severity(3); sys.stderr.flush(); keep, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try: os.dup2(null, 2); ort.register_execution_provider_library('cjkpdfopt.webgpu', w.get_library_path())      # 맥이 찍는 무해한 중복 경고를 감춘다
    finally: os.dup2(keep, 2); os.close(keep); os.close(null)
    d = [d for d in ort.get_ep_devices() if d.ep_name == w.get_ep_name() and d.device.type == ort.OrtHardwareDeviceType.GPU]
    if not d: raise RuntimeError('no GPU found')
    return d[0]

def has_gpu():
    try: _adapter(); return True
    except Exception: return False

def _same(a, b, size, thr=.14):
    """두 실행 결과가 같은가. 상자의 수와 이름이 같고 자리가 쪽의 0.2% 안이면 같다고 본다."""
    a, b = (r[0][r[0][:, 1] >= thr] for r in (a, b))
    if len(a) != len(b): return False
    k = lambda d: d[np.lexsort((d[:, 3].round(-1), d[:, 2].round(-1), d[:, 0]))]
    return not len(a) or bool((k(a)[:, 0] == k(b)[:, 0]).all() and np.abs(np.sort(a[:, 2:], 0) - np.sort(b[:, 2:], 0)).max() < .002 * size)

class Net:
    """영역 모형. CJKPDFOPT_DEVICE가 auto면 GPU를 먼저 쓰고, 안 되거나 결과가 CPU와 다르면 CPU로 돌아간다."""
    def __init__(self):
        self.want = os.environ.get('CJKPDFOPT_DEVICE') or 'auto'; self.cpu = self.gpu = None
        if self.want not in DEVICES: raise ValueError(f'CJKPDFOPT_DEVICE={self.want}')
        if self.want != 'cpu':
            try: self.gpu = _open(True)
            except Exception:
                if self.want == 'gpu': raise
        self.check = self.want == 'auto' and sys.platform != 'darwin'            # 맥 밖의 GPU는 시험하지 못했으니 첫 쪽을 CPU와 맞춰 본다

    def _cpu(self, x):
        self.cpu = self.cpu or _open(False); return self.cpu.run(None, x)

    def run(self, x):
        if self.gpu is None: return self._cpu(x)
        try: r = self.gpu.run(None, x)
        except Exception:
            if self.want == 'gpu': raise
            self.gpu = None; return self._cpu(x)
        if self.check:
            self.check = False; t = time.time(); self.gpu.run(None, x); g = time.time() - t; self._cpu(x); t = time.time(); c = self._cpu(x)
            if time.time() - t < g or not _same(r, c, 1 / min(x['scale_factor'][0]) * 800): self.gpu = None; return c
            self.cpu = None
        return r

@lru_cache(1)
def session(): return Net()

def _area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def _inter(a, b): return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))

def infer(rgb, thr):
    """모형 실행. 점수를 넘긴 상자와 그 사이의 앞뒤 관계만 돌려준다. CJKPDFOPT_CACHE가 있으면 결과를 남긴다."""
    h, w = rgb.shape[:2]; f = None
    if os.environ.get('CJKPDFOPT_CACHE'):
        import hashlib
        f = Path(os.environ['CJKPDFOPT_CACHE']) / (hashlib.md5(rgb.tobytes() + str(thr).encode()).hexdigest() + '.npz')
        if f.exists(): z = np.load(f); return z['det'], z['prec']
    x = cv2.resize(rgb, (800, 800), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    r = session().run({'im_shape': np.array([[800, 800]], 'f4'), 'image': x.transpose(2, 0, 1)[None],
                       'scale_factor': np.array([[800 / h, 800 / w]], 'f4')})
    det, qid, prec = r[0], r[2][0], r[3][0]
    k = np.flatnonzero(det[:, 1] >= thr); q = qid[k]; det, prec = det[k], prec[np.ix_(q, q)]
    if f: f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, det=det, prec=prec)
    return det, prec

def _dark(page, kept):
    """어두운 바탕에 흰 글자가 놓인 판은 다시 짜지 않고 그림으로 둔다."""
    h, w = page.raw.shape; f = 8; s = cv2.resize(page.raw, (w // f, h // f), interpolation=cv2.INTER_AREA)
    m = cv2.morphologyEx((s < (190 if page.digital else 150)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for x, y, bw, bh, a in st[1:]:
        if bw * bh < .03 * m.size or a < .5 * bw * bh or min(bw, bh) * f < .03 * min(h, w): continue
        if bw * bh > .9 * m.size: continue
        b = (float(x * f), float(y * f), float(min(w, (x + bw) * f)), float(min(h, (y + bh) * f)))
        inside = [k for k in kept if _inter(b, k[1]) > .6 * _area(k[1])]
        if any(ROLE[k[2]] == 'atomic' and _inter(b, k[1]) > .8 * _area(b) for k in kept): kept = [k for k in kept if k not in inside or ROLE[k[2]] == 'atomic']; continue
        if not inside: continue
        top = max(inside, key=lambda k: _area(k[1])); u = [b] + [k[1] for k in inside]
        kept = [k for k in kept if k not in inside] + [(top[0], (min(q[0] for q in u), min(q[1] for q in u), max(q[2] for q in u), max(q[3] for q in u)), 'image', 1.0)]
    return kept

def detect(page, thr=.35, low=.14) -> list[Block]:
    h, w = page.gray.shape
    det, prec = infer(page.rgb, low)
    q = [i for i in range(len(det)) if det[i, 1] >= low]
    kept = []
    for i in sorted(q, key=lambda i: -det[i, 1]):
        xs, ys = det[i, 2::2], det[i, 3::2]
        b = (max(0, float(xs.min())), max(0, float(ys.min())), min(w, float(xs.max())), min(h, float(ys.max())))
        if _area(b) < 16: continue
        lab = LABELS[int(det[i, 0])]
        if lab == 'inline_formula': continue
        if any(_inter(b, k[1]) > .7 * min(_area(b), _area(k[1])) and
               (_inter(b, k[1]) > .7 * max(_area(b), _area(k[1])) ) for k in kept): continue
        # 점수가 낮은 상자는 아무 데도 걸치지 않는 빈자리의 글일 때만 쓴다
        if det[i, 1] < thr and (ROLE[lab] == 'atomic' or any(_inter(b, k[1]) > .08 * min(_area(b), _area(k[1])) for k in kept)): continue
        kept.append((i, b, lab, float(det[i, 1])))
    kept = _dark(page, kept)
    # 포함 관계: 도판·표 안의 것은 도판에 맡기고, 글 덩어리를 감싼 큰 글 상자는 버린다
    out = []
    for k in kept:
        i, b, lab, s = k
        role = ROLE[lab]
        bad = False
        for j, c, l2, s2 in kept:
            if j == i: continue
            if ROLE[l2] == 'atomic' and _inter(b, c) > .8 * _area(b) and _area(c) > _area(b): bad = True
        if role == 'body':
            inner = [c for j, c, l2, _ in kept if j != i and ROLE[l2] != 'atomic' and _area(c) < _area(b) and _inter(b, c) > .85 * _area(c)]
            if inner:
                if sum(map(_area, inner)) > .6 * _area(b): bad = True
        if not bad: out.append(k)
    ids = [k[0] for k in out]
    P = prec[np.ix_(ids, ids)] if ids else np.zeros((0, 0))
    # 앞선다는 표를 많이 받은 순서. P[i,j]>0 이면 i가 j보다 먼저다.
    votes = (1 / (1 + np.exp(-np.clip(P, -30, 30)))).sum(1) if ids else []
    order = sorted(range(len(out)), key=lambda t: -votes[t])
    return [Block(out[t][2], ROLE[out[t][2]], out[t][3], out[t][1]) for t in order]
