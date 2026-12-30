"""칸이 어떤 부류인지 가린다. 글자가 무엇인지는 묻지 않는다.

마지막 부류 '잘못묶임'은 글자의 일부이거나 두 글자가 합쳐진 것이고, 글자를 묶을 때 쓴다.
부류: 보통 글자, 여는 괄호, 닫는 괄호, 문장부호, 가운뎃점, 작은 가나, 선(장음, 줄표, 말줄임), 로마자.
세로쓰기 글틀은 쪽을 반시계로 돌린 것이라 괄호, 선, 누운 로마자는 바로 서 있고 보통 글자는 누워 있다.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np

OTHER, OPEN, CLOSE, STOP, DOT, SMALL, BAR, LATIN, BAD = range(9)
NAMES = ['글자', '여는괄호', '닫는괄호', '문장부호', '가운뎃점', '작은가나', '선', '로마자', '잘못묶임']
CH, CW = 26, 48                                  # 1.3em x 2.4em
SETS = {OPEN: '「『（〔《〈【［｛〖([{“‘«', CLOSE: '」』）〕》〉】］｝〗)]}”’»', STOP: '、。，．,.；：;:！？!?', DOT: '・·‧',
        SMALL: 'ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶゝゞヽヾ', BAR: 'ー―—…～–‥'}
OF = {c: k for k, s in SETS.items() for c in s}

def klass(c):
    if c in OF: return OF[c]
    o = ord(c)
    return LATIN if 0x21 <= o < 0x250 or 0x370 <= o < 0x530 or 0x1E00 <= o < 0x2000 else OTHER

def feature(band, y_ref, em, x0, x1, gl, gr):
    """band: 글자 띠의 잉크(0/1). y_ref: 띠 안의 중심선. gl, gr: 앞뒤 간격(em). 앞뒤 글자도 함께 담는다."""
    x0, x1 = float(x0), max(float(x0) + 1, float(x1)); s = CH / (1.3 * em); cx = (x0 + x1) / 2
    a = int(max(0, cx - .52 * CW / s - 2)); b = int(min(band.shape[1], cx + .52 * CW / s + 2))
    g = band[:, a:b].astype(np.float32); k = max(1, int(round(1 / s)))
    if k > 1: g = cv2.blur(g, (k, k), borderType=cv2.BORDER_CONSTANT)
    M = np.float32([[s, 0, CW / 2 - s * (cx - a)], [0, s, CH / 2 - s * y_ref]])
    im = cv2.warpAffine(g, M, (CW, CH), flags=cv2.INTER_LINEAR)
    q = np.array([(x1 - x0) / em, min(gl, 1.2), min(gr, 1.2)], np.float32)
    return np.concatenate([(im * 255).ravel(), np.clip(q, 0, 2) * 127]).astype(np.uint8)

def unpack(X):
    """저장된 꼴을 모형 입력(잉크, 칸 자리 표시)으로 편다."""
    X = np.asarray(X, np.uint8); n = len(X); im = X[:, :CH * CW].reshape(n, 1, CH, CW).astype(np.float32) / 255
    w = X[:, CH * CW].astype(np.float32) / 127 * CH / 1.3 / 2
    d = np.abs(np.arange(CW) + .5 - CW / 2)[None]; m = np.clip(w[:, None] - d + .5, 0, 1)
    return np.concatenate([im, np.broadcast_to(m[:, None, None], im.shape)], 1).astype(np.float32)

@lru_cache(2)
def _net(v):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    return ort.InferenceSession(str(Path(__file__).with_name('marks_v.onnx' if v else 'marks_h.onnx')), o, providers=['CPUExecutionProvider'])

def predict(X, vertical):
    a = _net(bool(vertical)).run(None, {'x': unpack(np.stack(X))})[0]
    a = np.exp(a - a.max(1, keepdims=True)); return a / a.sum(1, keepdims=True)
