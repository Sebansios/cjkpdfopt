"""쪽 읽기: 래스터, 배경 정리, 기울기. 이후 단계는 여기서 나온 회색 그림만 본다."""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2, numpy as np, pymupdf

DPI = 300

@dataclass
class Page:
    index: int
    gray: np.ndarray            # 배경을 흰색으로 맞춘 회색 그림
    raw: np.ndarray             # 손대지 않은 회색 그림(도판용)
    ink: np.ndarray             # bool, 글자와 선
    rgb: np.ndarray             # 영역 모델 입력
    digital: bool               # 글자가 글꼴로 들어 있는 쪽
    chars: list = field(default_factory=list)   # digital일 때 (글자, x0,y0,x1,y1, 기준선)
    angle: float = 0.0

def _is_digital(p) -> bool:
    d = p.get_text('dict')
    area = abs(p.rect)
    if area <= 0: return False
    img = max((abs(pymupdf.Rect(i['bbox']) & p.rect) for i in p.get_image_info()), default=0)
    n = sum(len(s['text'].strip()) for b in d['blocks'] if b['type'] == 0 for l in b['lines'] for s in l['spans']
            if s.get('alpha', 255) > 0)
    return n > 30 and img < .6 * area

def flatten(raw):
    """종이색과 그늘을 흰색으로 민다."""
    h, w = raw.shape
    f = max(1, int(max(h, w) / 700))
    s = cv2.resize(raw, (w // f, h // f), interpolation=cv2.INTER_AREA)
    k = 2 * (max(s.shape) // 45) + 1
    bg = cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    bg = np.maximum(bg, 90)
    out = raw.astype(np.float32) / bg * 255
    flatten.soft = np.clip(out, 0, 255).astype(np.uint8)          # 흐린 획을 찾을 때 쓰는, 옅은 데를 자르지 않은 그림
    out = np.where(out > 225, 255, out * (255 / 225))
    return np.clip(out, 0, 255).astype(np.uint8)

def binarize(gray):
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    t = min(max(t, 110), 200)
    strong = gray < min(t, 165)
    ink = gray < max(t, 212)                     # 흐린 획은 진한 획과 이어져 있거나 충분히 크면 살린다
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    s = np.bincount(lab[strong], minlength=n)
    keep = (st[:, 4] >= 5) & (s >= np.maximum(2, .06 * st[:, 4]))
    keep[0] = False
    # 흐리게 찍힌 구두점처럼 진한 획이 하나도 없는 조각. 글 가까이에 있고, 빈 자리에는 그런 얼룩이 드물 때만 살린다
    m = np.maximum(st[:, 2], st[:, 3]); big = keep & (m > 8) & (m < 400)
    if big.sum() > 20:
        em = float(np.percentile(m[big], 70)); f = max(1, int(em / 10)); sm = cv2.resize(keep[lab].astype(np.uint8), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) > 0
        d = cv2.distanceTransform((~sm).astype(np.uint8), cv2.DIST_L2, 3) * f; base = keep[lab]
        # 212로 자르면 흐린 고리가 토막나므로 더 옅은 데까지 이어서 본다
        n2, l2, s2, _ = cv2.connectedComponentsWithStats((gray < 240).astype(np.uint8), connectivity=8)
        mn = np.full(n2, 255, np.uint8); np.minimum.at(mn, l2.ravel(), gray.ravel()); has = np.bincount(l2[base], minlength=n2) > 0
        weak = ~has & (s2[:, 4] >= max(12, .02 * em * em)) & (np.maximum(s2[:, 2], s2[:, 3]) < 1.3 * em) & (mn < 215); weak[0] = False
        c = np.clip(((s2[:, :2] + s2[:, 2:4] / 2) / f).astype(int), 0, [d.shape[1] - 1, d.shape[0] - 1]); dist = d[c[:, 1], c[:, 0]]
        near = weak & (dist < .75 * em); far = weak & (dist > 1.5 * em); an, af = max(1, (d < .75 * em).sum()), max(1, (d > 1.5 * em).sum())
        # 루비의 탁점처럼 작고 흐린 점. 글자에 바싹 붙어 있고, 빈 자리에는 그런 점이 훨씬 드물 때만 살린다
        dot = ~has & ~weak & (s2[:, 4] >= 6) & (np.maximum(s2[:, 2], s2[:, 3]) < .45 * em) & (mn < 185); dot[0] = False
        dn = dot & (dist < .25 * em); df = dot & (dist > 1.5 * em); dn &= df.sum() / af < .05 * dn.sum() / max(1, (d < .25 * em).sum())
        if far.sum() <= 3 or far.sum() / af < .25 * near.sum() / an: return base | near[l2] | dn[l2]
        binarize.faint = int(s2[near, 4].sum()); return base | dn[l2]
    return keep[lab]
binarize.faint = 0

def deepen(gray, ink):
    """쪽 전체가 옅게 찍힌 스캔은 획을 보통의 진하기로 당긴다. 그대로 두면 작은 고리와 구두점부터 빠진다."""
    if ink.sum() < 500: return gray
    k = 185 / max(1.0, 255 - float(np.percentile(gray[ink], 20)))
    return gray if k < 1.15 else np.clip(255 - (255 - gray.astype(np.float32)) * min(k, 2.2), 0, 255).astype(np.uint8)

def hairlines(soft, gray, ink):
    """진한 획에서 이어지는 아주 흐린 가는 획을 살린다. 대비를 세게 올린 스캔에서는 가로획이 종이만큼 옅어져 目이 세로획 둘로 보이곤 한다.
    둘레보다 어두운 가는 줄만 보고, 빈 종이의 얼룩이나 뒷면 글자보다 뚜렷할 때만 쓴다."""
    st = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:]; m = np.maximum(st[:, 2], st[:, 3]); m = m[(m > 8) & (m < 400)]
    if len(m) < 20: return gray, ink
    em = float(np.percentile(m, 70)); k = max(5, int(.22 * em) | 1)
    bh = cv2.morphologyEx(soft, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)); bh = cv2.subtract(bh, soft)
    d = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3); far = bh[d > .8 * em]
    halo = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; ring = bh[(d < .5 * em) & ~halo]
    t = max(9.0, 1.6 * float(np.percentile(far, 99.5)) if len(far) > 2000 else 24.0, 1.5 * float(np.percentile(ring, 95)))      # 글자 둘레에 번진 압축 잡티보다 뚜렷해야 한다
    w = bh > t
    n, lab, st, _ = cv2.connectedComponentsWithStats((w & ~halo).astype(np.uint8), connectivity=8)
    if n < 2: return gray, ink
    rim = cv2.dilate(halo.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; touch = np.bincount(lab[rim], minlength=n) > 0
    long_ = np.maximum(st[:, 2], st[:, 3]); deep = np.bincount(lab.ravel(), bh.ravel(), n) / np.maximum(1, st[:, 4])
    ok = touch & (long_ >= np.where(deep > 1.8 * t, .1, .2) * em) & (long_ < 1.3 * em) & (st[:, 4] < .15 * em * long_); ok[0] = False
    # 잡티는 모양이 너덜너덜하다. 곧고 속이 찬 가는 줄만 획으로 본다
    yy, xx = np.nonzero(ok[lab]); q = lab[yy, xx]; c = np.maximum(1, np.bincount(q, minlength=n)); mx, my = np.bincount(q, xx, n) / c, np.bincount(q, yy, n) / c
    dx, dy = xx - mx[q], yy - my[q]; a, b, e = np.bincount(q, dx * dx, n) / c, np.bincount(q, dy * dy, n) / c, np.bincount(q, dx * dy, n) / c
    r = np.sqrt((a - b) ** 2 / 4 + e * e); major, minor = np.sqrt(12 * ((a + b) / 2 + r) + 1), np.sqrt(12 * np.maximum(0, (a + b) / 2 - r) + 1)
    bar = (major > 2 * minor) & (st[:, 4] > .7 * major * minor); rag = deep[ok & ~bar]; ok &= bar
    if len(rag) > 20 and len(rag) > ok.sum(): ok &= deep > 1.5 * np.percentile(rag, 75)      # 잡티가 많은 쪽에서는 잡티보다 훨씬 뚜렷한 것만 살린다
    add = ok[lab]
    if not add.any(): return gray, ink
    add = (cv2.dilate(add.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & w & ~ink
    D = 255 - float(np.median(gray[ink])); f = float(np.clip(.85 * D / max(1.0, np.median(bh[add])), 1, 6))      # 둘레의 획보다 진해지지 않게 한다
    gray = gray.copy(); gray[add] = np.minimum(gray[add], 255 - np.clip(bh[add] * f, 0, D)).astype(np.uint8)
    return gray, ink | add

def _skew(ink):
    h, w = ink.shape
    f = max(1, max(h, w) // 1000)
    s = cv2.resize(ink.astype(np.uint8) * 255, (w // f, h // f), interpolation=cv2.INTER_AREA)
    m = min(s.shape) // 40
    s = s[m:-m, m:-m]
    H, W = s.shape
    def score(a):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1)
        r = cv2.warpAffine(s, M, (W, H)).astype(np.float32)
        return max(np.square(np.diff(r.sum(1))).sum() / W, np.square(np.diff(r.sum(0))).sum() / H)
    A = np.arange(-3, 3.01, .5); S = [score(a) for a in A]; a = A[int(np.argmax(S))]
    B = np.arange(a - .5, a + .51, .1); T = [score(b) for b in B]; b = float(B[int(np.argmax(T))])
    return b if max(T) > 1.08 * score(0) and abs(b) >= .15 else 0.0

def _settle(chars, lines, ink):
    """세로 글꼴의 글자 상자가 한 칸씩 밀려 나오는 PDF가 있다. 줄 처음과 끝의 잉크로 밀린 만큼을 재서 되돌린다."""
    H, W = ink.shape
    def has(c, d):
        z = ink[int(max(0, c[2] + d)):int(max(0, c[4] + d)), int(max(0, c[1])):int(max(0, c[3]))]; return bool(z.any())
    out = list(chars); F = list(lines.values())
    if sum(map(len, F)) < 3: return chars
    for L in ([sum(F, [])] if min(map(len, F)) < 6 else F):
        best = {}
        for f in (-1, -.5, 0, .5, 1):
            s = 0
            for a, b in L:
                p, q = chars[a], chars[b - 1]; e = p[3] - p[1]
                s += has(p, f * e) + has(q, f * e) - has(p, (f - 1) * e) - has(q, (f + 1) * e)
            best[f] = s / len(L) - .02 * abs(f)
        f = max(best, key=best.get)
        if f and best[f] > best[0] + .25:
            for a, b in L:
                for k in range(a, b): c = chars[k]; d = f * (c[3] - c[1]); out[k] = (c[0], c[1], c[2] + d, c[3], c[4] + d, c[5])
    return out

def _garbled(chars):
    """글자 코드표가 깨진 PDF. 서로 상관없는 문자권 부호가 섞여 나오면 글자의 뜻을 믿지 않고 그림으로만 다룬다."""
    t = [ord(ch) for c in chars for ch in c[0] if not ch.isspace()]
    if len(t) < 30: return False
    odd = [o for o in t if o < 32 or 0x530 <= o < 0x1100 or 0x1200 <= o < 0x1D00 or 0xA000 <= o < 0xAC00 or o == 0xFFFD]
    return len(odd) > .15 * len(t) and len({o >> 7 for o in odd}) >= 4

def _gutter(raw):
    """책등과 종이 가장자리의 세로 그림자를 지운다. 위에서 아래까지 이어진 굵은 띠만 본다."""
    H, W = raw.shape; f = np.median(raw); d = (raw < f - 45).mean(0); k = max(3, W // 400)
    d = np.convolve(d, np.ones(k) / k, 'same'); on = np.r_[False, d > .3, False].astype(np.int8); e = np.flatnonzero(np.diff(on))
    for a, b in zip(e[::2], e[1::2]):
        if .004 * W < b - a < .08 * W and d[a:b].max() > .8: raw[:, max(0, a - k):b + k] = f

def unrotate(p):
    """쪽의 회전을 없앤다. 재단 상자가 있는 쪽에서 그냥 없애면 상자가 어긋나 글이 잘리므로 상자도 함께 돌린다."""
    r = p.rotation
    if not r: return
    m, c = p.mediabox, p.cropbox; x0, y0, x1, y1 = c.x0 - m.x0, c.y0 - m.y0, c.x1 - m.x0, c.y1 - m.y0; W, H = m.width, m.height
    if c == m: p.remove_rotation(); return
    p.set_cropbox(m); p.remove_rotation(); n = p.mediabox
    q = {90: (H - y1, x0, H - y0, x1), 180: (W - x1, H - y1, W - x0, H - y0), 270: (y0, W - x1, y1, W - x0)}[r]
    p.set_cropbox((pymupdf.Rect(q) + (n.x0, n.y0, n.x0, n.y0)) & n)

def load(doc, i) -> Page:
    p = doc[i]
    unrotate(p)
    dig = _is_digital(p)
    z = min(DPI / 72, 4200 / max(p.rect.width, p.rect.height))
    if not dig:                                  # 스캔은 원래 해상도보다 크게 뜨지 않는다
        info = p.get_image_info()
        if info:
            b = max(info, key=lambda i: abs(pymupdf.Rect(i['bbox'])))
            bb = pymupdf.Rect(b['bbox']); bw = bb.width
            if bw > .5 * p.rect.width and bb.height > 0:
                # 이미지가 눕혀 놓였을 수 있어 넓이로 잰다
                z = min(max((b['width'] * b['height'] / (bw * bb.height)) ** .5, 1800 / max(p.rect.width, p.rect.height)), 4200 / max(p.rect.width, p.rect.height))
    px = p.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False, colorspace=pymupdf.csRGB)
    rgb = np.frombuffer(px.samples, np.uint8).reshape(px.h, px.stride)[:, :px.w * 3].reshape(px.h, px.w, 3).copy()
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if not dig: _gutter(raw)
    gray = raw.copy() if dig else flatten(raw)
    binarize.faint = 0; ink = binarize(gray)
    if not dig:                                  # 글자가 작게 찍힌 쪽은 늘려서 본다. 몇 픽셀짜리 마침표와 쉼표는 그대로는 잡티와 가려지지 않는다
        m = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:, 2:4].max(1); m = m[(m > 5) & (m < 400)]
        f = min(2.0, 30 / float(np.percentile(m, 75)), 4200 / max(raw.shape)) if len(m) > 40 else 1
        if f > 1.2:
            rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC); raw = cv2.resize(raw, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            gray = flatten(raw); binarize.faint = 0; ink = binarize(gray)
        g = deepen(gray, ink)
        if g is not gray: gray = g; binarize.faint = 0; ink = binarize(gray)
        gray, ink = hairlines(flatten.soft, gray, ink)
    if not dig:                                  # 누운 쪽을 바로 세운다
        from . import orient
        st = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:]; m = np.maximum(st[:, 2], st[:, 3]); q = (m > 8) & (m < 400)
        t = orient.turns(ink, float(np.percentile(m[q], 75))) if q.sum() > 40 and (raw < 150).mean() < .15 else 0
        if t: rgb, raw, gray, ink = (np.rot90(a, t).copy() for a in (rgb, raw, gray, ink))
    ang = 0.0
    if not dig:
        ang = _skew(ink)
        if ang:
            h, w = raw.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1)
            wr = lambda a, bv: cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
            rgb, raw, gray = wr(rgb, (255,) * 3), wr(raw, 255), wr(gray, 255)
            ink = binarize(gray)
    chars = []; first = {}
    if dig:
        for b in p.get_text('rawdict')['blocks']:
            for l in b.get('lines', []):
                k0 = len(chars)
                for s in l['spans']:
                    for c in s['chars']:
                        x0, y0, x1, y1 = (v * z for v in (c['bbox'][0] - p.rect.x0, c['bbox'][1] - p.rect.y0, c['bbox'][2] - p.rect.x0, c['bbox'][3] - p.rect.y0))
                        chars.append((c['c'], x0, y0, x1, y1, (c['origin'][1] - p.rect.y0) * z if abs(l['dir'][0]) > .9 else None))
                if abs(l['dir'][1]) > .9 and len(chars) > k0:          # 글자마다 줄이 갈려 나오는 글꼴은 이어진 글자끼리 한 줄로 잇는다
                    f = first.setdefault(l['spans'][0]['font'], []); c, q = chars[k0], chars[k0 - 1] if k0 else None
                    if f and f[-1][1] == k0 and abs(c[1] + c[3] - q[1] - q[3]) < .5 * (c[3] - c[1]) and -.3 < (c[2] - q[4]) / max(1, c[3] - c[1]) < 1.2: f[-1] = (f[-1][0], len(chars))
                    else: f.append((k0, len(chars)))
        chars = _settle(chars, first, ink)
        if _garbled(chars): chars = []
    q = Page(i, gray, raw, ink, rgb, dig, chars, ang); q.faint = binarize.faint; return q
