"""쪽이 누워 있는지 글자 모양으로 가린다. 글자 조각마다 0, 90, 180, 270도 가운데 하나로 투표한다."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np
N = 32

def glyph(im):
    """잉크 조각을 긴 변 28화소의 정사각형에 앉힌다."""
    h, w = im.shape; s = 28 / max(h, w); q = cv2.resize(im.astype(np.float32), (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    o = np.zeros((N, N), np.float32); y, x = (N - q.shape[0]) // 2, (N - q.shape[1]) // 2; o[y:y + q.shape[0], x:x + q.shape[1]] = q; return o

@lru_cache(1)
def _net():
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 1
    return ort.InferenceSession(str(Path(__file__).with_name('orient.onnx')), o, providers=['CPUExecutionProvider'])

def turns(ink, em):
    """바로 세우려면 반시계로 몇 번(90도 단위) 돌려야 하는가."""
    k = max(1, int(.13 * em)); m = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ok = np.flatnonzero((np.minimum(st[:, 2], st[:, 3]) > .6 * em) & (np.maximum(st[:, 2], st[:, 3]) < 1.35 * em)); ok = ok[ok > 0]
    if len(ok) < 25: return 0
    if len(ok) > 400: ok = np.random.default_rng(0).choice(ok, 400, replace=False)
    X = np.stack([glyph(ink[y:y + h, x:x + w]) for x, y, w, h, _ in st[ok]])[:, None]
    a = _net().run(None, {'x': X})[0]; a = a - a.max(1, keepdims=True); p = a - np.log(np.exp(a).sum(1, keepdims=True)); s = p.clip(-4).mean(0)
    b = int(np.argmax(s)); return b if s[b] - s[0] > .6 and s[b] > -1 else 0
