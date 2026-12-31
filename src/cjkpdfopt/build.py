"""쪽을 영역으로, 영역을 문단으로, 문단을 조판 재료로 바꾼다. 잉크 한 점마다 간 곳을 적어 검산한다."""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import Counter
import zlib
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from . import layout, text as T, marks as M
from .flow import Glyph, Para, Pic, Composer, Device

class Img:
    """눌러 담은 그림. 책 한 권을 메모리에 올리려면 쪽 그림을 그대로 들고 있을 수 없다."""
    def __init__(self, a):
        self.shape = a.shape; self.bits = a.dtype == bool
        self.z = zlib.compress((np.packbits(a) if self.bits else a).tobytes(), 1)
    def get(self):
        a = np.frombuffer(zlib.decompress(self.z), np.uint8); n = self.shape[0] * self.shape[1]
        return (np.unpackbits(a, count=n).astype(bool) if self.bits else a).reshape(self.shape)

@dataclass
class Work:
    index: int
    shape: tuple
    chars: list
    blocks: list
    st: np.ndarray
    own: np.ndarray            # 잉크 덩어리 → 영역 번호. -1 주인 없음, -2 잡티, -3 괘선
    em: float = 0.0
    frame: dict = field(default_factory=dict)
    audit: dict = field(default_factory=dict)

def rbox(b, w): return (b[1], w - b[2], b[3], w - b[0])

def cc_em(st):
    m = np.maximum(st[1:, 2], st[1:, 3]); a = st[1:, 4]
    k = (m > 8) & (m < 400)
    if not k.any(): return 30.0
    m, a = m[k].astype(float), a[k].astype(float); o = np.argsort(m); c = np.cumsum(a[o])
    return float(m[o][np.searchsorted(c, .6 * c[-1])])

def claim(page):
    """잉크 덩어리마다 주인 영역을 하나씩 정한다."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(page.ink.astype(np.uint8), connectivity=8)
    B = layout.detect(page); H, W = page.ink.shape
    out = np.ones(n, bool); cx, cy = st[:, 0] + st[:, 2] / 2, st[:, 1] + st[:, 3] / 2          # 도판과 표 안의 큰 글자는 글 크기를 재는 데서 뺀다
    for b in B:
        if b.role == 'atomic': out &= ~((cx > b.box[0]) & (cx < b.box[2]) & (cy > b.box[1]) & (cy < b.box[3]))
    out[0] = True; em = cc_em(st[out] if out.sum() > 80 else st)
    own = np.full(n, -1, np.int32)
    area = [(b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) for b in B]
    pad = .12 * em
    for i in sorted(range(len(B)), key=lambda i: -area[i] - (1e12 if B[i].role == 'atomic' else 0)):
        x0, y0, x1, y1 = B[i].box
        ox = np.minimum(st[:, 0] + st[:, 2], x1 + pad) - np.maximum(st[:, 0], x0 - pad); oy = np.minimum(st[:, 1] + st[:, 3], y1 + pad) - np.maximum(st[:, 1], y0 - pad)
        f = np.clip(ox, 0, None) * np.clip(oy, 0, None) / np.maximum(1, st[:, 2] * st[:, 3])
        own[f > .5] = i
    # 긴 괘선: 가늘고 길면 글이 아니다
    long_ = np.maximum(st[:, 2], st[:, 3]) > 3.2 * em; mx = np.maximum(st[:, 2], st[:, 3]); thin = (np.minimum(st[:, 2], st[:, 3]) < .3 * em) | ((st[:, 4] / np.maximum(1, mx) < .2 * em) & (np.minimum(st[:, 2], st[:, 3]) < .04 * mx))
    atom = np.array([b.role == 'atomic' for b in B] + [False])
    inatom = atom[np.where(own >= 0, own, len(B))]
    own[long_ & thin & ~inatom] = -3
    sparse = long_ & (st[:, 4] < .12 * st[:, 2] * st[:, 3]) & (st[:, 2] > 6 * em) & (st[:, 3] > 6 * em) & ~inatom
    own[sparse] = -3
    edge = (st[:, 0] <= 2) | (st[:, 1] <= 2) | (st[:, 0] + st[:, 2] >= W - 2) | (st[:, 1] + st[:, 3] >= H - 2)
    own[(own == -1) & edge] = -2
    own[(own == -1) & (np.maximum(st[:, 2], st[:, 3]) < .16 * em)] = -2
    # 쪽의 글 방향을 어림해 두고, 한 줄로 이어진 잉크는 다수결로 한 영역에 모은다
    vt = 0.0
    for b, a in zip(B, area):
        bw, bh = b.box[2] - b.box[0], b.box[3] - b.box[1]
        if b.role in ('atomic', 'drop'): continue
        if min(bw, bh) < 1.7 * em: vt += (4 if max(bw, bh) > 5 * min(bw, bh) else 0) * a * (1 if bh > bw else -1)
        else: vt += a * (1 if b.label == 'vertical_text' else -1)
    vt = vt > 0; kf, kc = max(1, int(.4 * em)), max(1, int(.1 * em))
    inatom = atom[np.where(own >= 0, own, len(B))]
    m = ((own[lab] >= 0) & ~inatom[lab] & (lab > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((kf, kc) if vt else (kc, kf), np.uint8))
    gn, gl, gs, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ok = (gs[:, 2] if vt else gs[:, 3]) <= 1.6 * em; ok[0] = False
    ci = np.clip(cen.astype(int), 0, [W - 1, H - 1]); cg = np.zeros(n, int); vis = np.flatnonzero((own >= 0) & ~inatom)
    for i in vis[vis > 0]:
        x, y, w, h, _ = st[i]; q = lab[y, x:x + w] == i; cg[i] = gl[y, x + int(np.argmax(q))]
    vote = {}
    for i in vis:
        if cg[i] and ok[cg[i]]: d = vote.setdefault(cg[i], Counter()); d[own[i]] += int(st[i, 4])
    for i in vis:
        d = vote.get(cg[i])
        if d and len(d) > 1: own[i] = d.most_common(1)[0][0]
    # 주인 없는 글자 크기 잉크를 모은다
    orp = np.flatnonzero(own == -1); orp = orp[orp > 0]
    if len(orp):
        m = np.zeros((H, W), np.uint8)
        for i in orp: x, y, w, h, _ = st[i]; m[y:y + h, x:x + w] = 1
        k, k2 = int(2.6 * em) | 1, int(.8 * em) | 1; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k2) if vt else (k2, k), np.uint8))
        gn, gl, gs, gc = cv2.connectedComponentsWithStats(m, connectivity=8)
        txt = [b for b in B if b.role not in ('drop',)]
        hull = (min((b.box[0] for b in txt), default=0), min((b.box[1] for b in txt), default=0), max((b.box[2] for b in txt), default=W), max((b.box[3] for b in txt), default=H))
        for g in range(1, gn):
            x, y, w, h, _ = gs[g]; ids = [i for i in orp if gl[int(cen[i][1]), int(cen[i][0])] == g or (x <= st[i][0] and y <= st[i][1] and st[i][0] + st[i][2] <= x + w and st[i][1] + st[i][3] <= y + h)]
            if not ids: continue
            ink = st[ids, 4].sum(); big = max(st[i][2:4].max() for i in ids)
            if big < .35 * em or ink < .06 * em * em: own[ids] = -2; continue
            d = [(max(b.box[0] - x - w, x - b.box[2], 0) + max(b.box[1] - y - h, y - b.box[3], 0), j) for j, b in enumerate(B)]
            dist, j = min(d, default=(1e9, -1))
            if dist < .9 * em and B[j].role != 'drop' and (B[j].role == 'atomic' or max(w, h) < 4 * em):
                own[ids] = j; b = B[j].box; B[j].box = (min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)); continue
            out = y + h < hull[1] or y > hull[3] or x + w < hull[0] or x > hull[2]
            if out and min(w, h) < 2.2 * em:           # 본문 바깥 여백의 한 줄짜리는 머리말·쪽번호로 본다
                B.append(layout.Block('orphan', 'drop', 0, (x, y, x + w, y + h), origin='rescue')); own[ids] = len(B) - 1; continue
            if big > 4 * em and (x < .04 * W or y < .04 * H or x + w > .96 * W or y + h > .96 * H): own[ids] = -2; continue
            if ink < .1 * w * h and big > 4 * em: own[ids] = -3; continue        # 속 빈 틀
            nb = layout.Block('orphan', 'body' if min(w, h) < 6 * em and big < 2.5 * em else 'atomic', 0, (x, y, x + w, y + h), origin='rescue')
            B.append(nb); own[ids] = len(B) - 1
    # 구조한 영역을 읽기 순서에 끼운다
    order = [i for i, b in enumerate(B) if b.origin == 'model']
    for i, b in enumerate(B):
        if b.origin == 'model': continue
        def dd(j):
            c = B[j].box; q = b.box
            return max(c[0] - q[2], q[0] - c[2], 0) + max(c[1] - q[3], q[1] - c[3], 0)
        if order:
            k = min(range(len(order)), key=lambda k: dd(order[k])); c = B[order[k]].box
            after = b.box[1] >= c[1] if B[order[k]].label != 'vertical_text' else b.box[0] <= c[0]
            order.insert(k + after, i)
        else: order.append(i)
    inv = {o: k for k, o in enumerate(order)}
    own = np.array([inv[o] if o >= 0 else o for o in own], np.int32)
    B = [B[o] for o in order]
    # 연한 글씨는 덩어리마다 진하게 만든다
    mn = np.full(n, 255, np.uint8); np.minimum.at(mn, lab.ravel(), page.gray.ravel()); gain = np.clip(225 / np.maximum(1, 255 - mn.astype(np.float32)), 1, 3); gain[0] = 1; gain[st[:, 4] < 8] = 1
    page.gain = gain
    for i, b in enumerate(B): _pack(page, b, i, lab, st, own, em)
    return Work(page.index, page.gray.shape, page.chars, B, st, own, em, audit=dict(faint=getattr(page, 'faint', 0)))

def _pack(page, b, i, lab, st, own, em):
    """영역마다 필요한 조각만 남긴다. 글은 제 잉크만 남긴 회색과 잉크 지도, 도판은 원화."""
    H, W = page.gray.shape; ids = np.flatnonzero(own == i); pad = 2 if b.role == 'atomic' else .2 * em
    x0, y0, x1, y1 = b.box; x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad + 1, y1 + pad + 1
    b.n = len(ids); b.ink_z = b.gray_z = None
    if b.role == 'drop' and b.label.endswith('_image'): return
    if len(ids):
        s = st[ids]; x0, y0, x1, y1 = min(x0, s[:, 0].min()), min(y0, s[:, 1].min()), max(x1, (s[:, 0] + s[:, 2]).max()), max(y1, (s[:, 1] + s[:, 3]).max())
    X0, Y0, X1, Y1 = b.crop = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    L = lab[Y0:Y1, X0:X1]; o = own[L]; mine = (o == i) & (L > 0); g = page.gray[Y0:Y1, X0:X1]
    if b.role == 'atomic':
        r = page.raw[Y0:Y1, X0:X1]; white = np.percentile(page.raw[::9, ::9], 90)      # 종이색
        photo = b.label in ('image', 'chart') and g.size and ((r > 30) & (r < .82 * white)).mean() > .25
        im = (page.raw[Y0:Y1, X0:X1] if photo else g).copy(); al = (o >= 0) & ~mine & (L > 0)
        if al.any() and not photo: im[cv2.dilate(al.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
        b.gray_z = Img(im)
    else:
        k = page.gain[np.where(mine, L, 0)].astype(np.float32); k = cv2.dilate(k, np.ones((5, 5), np.uint8)); g = 255 - np.clip((255 - g.astype(np.float32)) * k, 0, 255)
        b.ink_z = Img(mine); b.gray_z = Img(np.where(cv2.dilate(mine.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, g, 255).astype(np.uint8))

def _rot(a, v): return np.rot90(a, 1) if v else a

def directions(works):
    """문서의 방향을 먼저 정하고, 반대 방향은 증거가 뚜렷한 덩어리에만 준다."""
    tot = 0.0; ev = []; T_ = {}
    for w in works:
        t0 = tot; N = 0.0
        for i, b in enumerate(w.blocks):
            if b.role in ('atomic', 'drop'): continue
            x0, y0, x1, y1 = map(int, b.box); bw, bh = x1 - x0, y1 - y0; e = w.em
            X, Y = b.crop[:2]; ink = b.ink_z.get()[max(0, y0 - Y):y1 - Y, max(0, x0 - X):x1 - X]; n = float(ink.sum())
            if n == 0: b.vertical = None; continue
            N += n; lab = 1 if b.label == 'vertical_text' else -1
            s = 0.0; tot += .3 * n * lab
            if min(bw, bh) > 2.3 * e:
                s = T.direction_score(ink)
                if min(bw, bh) > 4 * e: tot += n * float(np.clip(s, -.15, .15)) / .15
            elif min(bw, bh) < 1.7 * e and max(bw, bh) > 5 * min(bw, bh): tot += 4 * n * (1 if bh > bw else -1)      # 한 줄짜리 상자의 모양이 가장 확실하다
            r = None
            if min(ink.shape) < 1.7 * e: r = [q - p for p, q in T.runs(~ink.any(1 if bh > bw else 0))][1:-1]
            ev.append((b, s, r, (bh, bw), e, lab, w.index))
        T_[w.index] = (tot - t0) / N if N else 0.0
    v = tot > 0
    V = {i: (t > 0) if abs(t) > .9 else v for i, t in T_.items()}      # 가로 글과 세로 글이 이어진 책이 있으므로 뚜렷한 쪽은 제 방향을 따른다
    for w in works:
        w.vertical = V.get(w.index, v)
        for b in w.blocks: b.vertical = w.vertical
    for b, s, r, (h, w), e, lab, wi in ev:
        v = V[wi]; sg = 1 if v else -1
        if lab == sg: continue                              # 모형도 문서와 같은 방향이라고 본다
        if min(h, w) > 4 * e: b.vertical = (s > 0) if abs(s) > .12 else v
        elif min(h, w) < 1.7 * e and max(h, w) > 4 * e and (h > w) != v:
            if not r or np.median(r) < .35 * e: b.vertical = not v
        elif min(h, w) >= 1.7 * e and s * sg < -.15: b.vertical = not v
    return tot > 0

def furniture(works):
    """머리말·쪽번호가 여러 쪽에서 같은 높이에 나오면, 모형이 놓친 쪽의 같은 자리 한 줄도 뺀다."""
    ys = [(w.index, (b.box[1] + b.box[3]) / 2 / w.shape[0]) for w in works for b in w.blocks if b.role == 'drop' and b.label in ('header', 'number', 'footer')]
    for w in works:
        tx = [b for b in w.blocks if b.role != 'drop']
        for b in tx:
            if b.role == 'atomic' or b.box[3] - b.box[1] > 1.9 * w.em or len(tx) < 2: continue
            y = (b.box[1] + b.box[3]) / 2
            top = all(o is b or o.box[1] > b.box[3] + .5 * w.em for o in tx); bot = all(o is b or o.box[3] < b.box[1] - .5 * w.em for o in tx)
            n = {i for i, q in ys if i != w.index and abs(q * w.shape[0] - y) < .5 * w.em}
            if (top or bot) and len(n) >= 2: b.role = 'drop'

def side_furniture(works, v):
    """가로 문서의 좌우 여백에 세로로 선 한 줄은 머리말로 본다."""
    for w in works:
        tx = [b for b in w.blocks if b.role != 'drop']
        for b in tx:
            x0, y0, x1, y1 = b.box
            if v or len(tx) < 3 or x1 - x0 > 1.9 * w.em or y1 - y0 < 4 * (x1 - x0) or b.role == 'atomic' and b.label != 'orphan': continue
            if all(o is b or o.box[0] > x1 + .4 * w.em for o in tx) or all(o is b or o.box[2] < x0 - .4 * w.em for o in tx): b.role = 'drop'

def _cells(w, lang, ww):
    """한 쪽의 줄을 글자 칸으로 나누고 칸 사이 간격을 돌려준다."""
    gaps = []
    for i, b in enumerate(w.blocks):
        if b.role in ('atomic', 'drop') or not b.lines: continue
        X0, Y0, X1, Y1 = b.crop; ch = []; ink = _rot(b.ink_z.get(), b.vertical)
        for c in w.chars:
            mx, my = (c[1] + c[3]) / 2, (c[2] + c[4]) / 2
            if X0 <= mx <= X1 and Y0 <= my <= Y1:
                q = (c[1] - X0, c[2] - Y0, c[3] - X0, c[4] - Y0)
                if b.vertical: q = rbox(q, X1 - X0)
                ch.append((c[0], *q, c[5] - Y0 if c[5] is not None and not b.vertical else None))
        heads = T.tall_heads(b.lines, ink, b.em) if lang != 'en' and b.role == 'body' and len(b.lines) > 1 else {}
        if heads: ink = ink.copy()
        for i0, (cs, _) in heads.items():
            for c in cs: ink[max(0, c.box[0]):c.box[1], int(c.x0):int(c.x1)] = False
        for i0, l in enumerate(b.lines):
            lc = [c for c in ch if l.b0 - .1 * b.em <= (c[2] + c[4]) / 2 <= l.b1 + .1 * b.em]
            l.em = b.em
            # 글꼴 글자가 줄의 잉크를 거의 덮을 때만 믿는다
            cov = 0
            if lc:
                m = np.zeros(ink.shape[1] + 2, bool)
                for c in lc: m[max(0, int(c[1]) - 1):int(c[3]) + 2] = True
                col = ink[int(l.b0):int(l.b1)].any(0); cov = (col & m[:len(col)]).sum() / max(1, col.sum())
            T.segment(l, ink, lc if cov > .9 else [], lang, ww, b.vertical)
            bl = [c[5] for c in lc if c[5] is not None and not c[0].isspace()] if cov > .9 else []
            if len(bl) > 3 and l.cells: l.ref = (0.0, float(np.median(bl)) - .37 * b.em)
            if l.cells:                              # 양 끝 칸이 빈자리의 먼지까지 물지 않게 한다
                p, q = l.cells[0], l.cells[-1]; u = np.flatnonzero(ink[int(max(0, l.y0)):int(np.ceil(l.y1))].any(0)); u0, u1 = (u[0], u[-1] + 1) if len(u) else (p.x0, q.x1)
                p.cut0 = max(p.cut0, min(u0 - 2, p.x0 - .3 * b.em)); q.cut1 = min(q.cut1, max(u1 + 2, q.x1 + .3 * b.em))
                l.dust = []                          # 글에서 멀리 떨어진 깨알만 한 점은 글자 폭을 늘리므로 뺀다
                for left, z0, z1 in ((True, p.cut0, p.x0 - .8 * b.em), (False, q.x1 + .8 * b.em, q.cut1)):
                    z0, z1 = max(0, int(z0)), int(np.ceil(z1))
                    if z1 <= z0: continue
                    y0, y1 = int(max(0, l.y0)), int(np.ceil(l.y1)); far = ink[y0:y1, z0:z1]; near_ = ink[y0:y1, int(max(0, p.x0 - .8 * b.em)):max(0, int(p.x0))] if left else ink[y0:y1, int(np.ceil(q.x1)):int(q.x1 + .8 * b.em)]
                    if far.any() and far.sum() < .012 * b.em ** 2 and not near_.any():
                        l.dust.append((y0, y1, z0, z1))
                        if left: p.cut0 = p.x0 - .3 * b.em
                        else: q.cut1 = q.x1 + .3 * b.em
                for c in l.cells[1:]:                # 올려 찍은 주석 번호는 앞 글자에 붙인다
                    if not c.brk or c.x1 - c.x0 > .8 * b.em or c.kind == M.OPEN or getattr(c, 'po', 0) > .25 or c.text[:1] in T.NO_END and c.text: continue
                    r = np.flatnonzero(ink[max(0, int(l.y0)):int(np.ceil(l.y1)), int(c.x0):int(np.ceil(c.x1))].any(1))
                    if len(r) and .35 * b.em < r[-1] - r[0] < .75 * b.em and max(0, int(l.y0)) + (r[0] + r[-1]) / 2 < l.ref[0] * c.x0 + l.ref[1] - .15 * b.em: c.brk = False
            gaps += [c.gap for c in l.cells[1:]]
            if i0 in heads:
                cs = heads[i0][0]
                if l.cells: l.cells[0].brk = False; l.cells[0].gap = .35
                l.cells = cs + l.cells; l.x0 = cs[0].x0
                if i0 + 1 < len(b.lines): b.lines[i0 + 1].x0 = cs[0].x0
    return gaps

def analyze(works, lang, jobs=1):
    furniture(works)
    v = directions(works); side_furniture(works, v); med_h = np.median([q.shape[0] for q in works])
    for rnd in (0, 1):
        for w in works:
            ems = []
            for i, b in enumerate(w.blocks):
                if b.role in ('atomic', 'drop'): continue
                if not b.n: b.lines = []; continue
                f = _rot(b.ink_z.get(), b.vertical)
                b.lines, b.em = T.find_lines(f, *((w.body,) if rnd else (w.em, (.45, 1.9))))
                if lang != 'en' and b.lines: b.em = T.true_em(b.em, b.lines, f)
                if rnd: b.runs = [(q - p) / b.em for l in b.lines for p, q in T.runs(f[int(l.b0):int(l.b1)].any(0))]
                if b.role == 'body' and b.vertical == w.vertical and b.lines: ems.append((b.em, float(f.sum())))
            if ems:
                ems.sort(); c = np.cumsum([x[1] for x in ems]); w.body = ems[int(np.searchsorted(c, .5 * c[-1]))][0]
        for w in works:                                          # 방향이 같은 쪽끼리 본문 크기를 견준다
            got = [q.body for q in works if hasattr(q, 'body') and q.vertical == w.vertical and abs(q.shape[0] - w.shape[0]) < .1 * w.shape[0]] or [q.body for q in works if hasattr(q, 'body')]
            w.med = float(np.median(got)) if got else float(np.median([q.em for q in works]))
        for w in works:
            med = w.med
            w.body = getattr(w, 'body', med)
            same = abs(w.shape[0] - med_h) < .1 * w.shape[0]
            if same and not .8 < w.body / med < 1.25: w.body = med
    # 칸 나누기. 온전한 글자 폭(장평)을 문서에서 먼저 잰다
    ws = []
    for w in works:
        for b in w.blocks:
            if b.role != 'body': continue
            if b.lines: ws += b.runs
    ws = np.array([x for x in ws if .62 < x < 1.1]); ww = .92
    if len(ws) > 80: ww = float(np.clip(np.percentile(ws, 70), .72, 1.0))
    cut = lambda w: _cells(w, lang, ww)
    if jobs > 1:                                                 # 쪽마다 따로라서 나란히 해도 결과가 같다
        with ThreadPoolExecutor(jobs) as ex: gaps = [g for r in ex.map(cut, works) for g in r]
    else: gaps = [g for w in works for g in cut(w)]
    g = np.array([x for x in gaps if .02 < x < .9]); thr = .24
    if lang in ('ko', 'en') and len(g) > 50:
        h, e = np.histogram(g, 44, (.02, .9)); c = (e[1:] + e[:-1]) / 2; best = -1
        for k in range(3, 20):
            a, z = h[:k].sum(), h[k:].sum()
            if a and z:
                s = a * z * ((h[:k] * c[:k]).sum() / a - (h[k:] * c[k:]).sum() / z) ** 2
                if s > best: best, thr = s, e[k]
        thr = float(np.clip(thr, .15, .32))
    elif lang in ('ja', 'zh'): thr = 9.0
    far, wide = None, 0.0                                        # 한글 낱말 사이의 문턱과, 자간이 보통보다 넓은 만큼
    if lang == 'ko':
        z = [(c.gap, f) for w in works for b in w.blocks if b.role == 'body' for l in b.lines for p, c in zip(l.cells, l.cells[1:]) if (f := T.pitch(p, c, l.em)) is not None]
        if z:
            z = np.array(z); far, near_ = T.valley(z[:, 1], .2, 1.3), T.valley(z[:, 0], -.05, .95)
            if near_ is not None: thr = float(np.clip(near_, .15, .5))
            if far is not None: wide = float(np.clip(np.median(z[z[:, 1] <= far, 0]) - .11, 0, .2))
    ends = []
    for w in works:
        for b in w.blocks:
            ink = _rot(b.ink_z.get(), b.vertical) if b.lines else None
            for l in b.lines:
                digital = any(c.text for c in l.cells)
                if not digital:
                    for p, c in zip(l.cells, l.cells[1:]):
                        f = T.pitch(p, c, l.em) if far is not None else None
                        c.space = c.gap > thr if f is None else f > far
                    T.mark_latin(l, ink, .2 if lang in ('ja', 'zh') else thr)
                    if lang == 'en':
                        for c in l.cells: c.brk = c.space
                    if l.latin:                              # 로마자 줄은 글자 밑선이 기준이다
                        bt = [int(np.flatnonzero(ink[int(l.b0):int(l.b1), int(c.x0):int(np.ceil(c.x1))].any(1))[-1]) + 1 for c in l.cells]
                        l.ref = (0.0, l.b0 + float(np.median(bt)) - .37 * b.em)
                else: ends.append(bool(l.end_space))
    for w in works: _same_size(w)
    f = float(np.mean(ends)) if ends else 0
    return dict(vertical=v, width=ww, space_thr=thr, wide=wide, end_space=f if .1 < f < .95 else None, split=_splits(works, f if len(ends) > 20 else None) if lang == 'ko' else False)

def _same_size(w):
    """괄호나 낫표가 많은 짧은 문단은 줄 높이가 부풀어 글이 커 보인다. 글자 키가 본문과 같으면 같은 크기로 본다."""
    H = {}
    for i, b in enumerate(w.blocks):
        if b.role != 'body' or not b.lines or b.vertical != w.vertical: continue
        ink = _rot(b.ink_z.get(), b.vertical); h = []
        for l in b.lines:
            for c in l.cells:
                if c.box or c.kind != M.OTHER or c.x1 - c.x0 < .6 * w.body: continue
                q = np.flatnonzero(ink[max(0, int(l.b0) - 2):int(l.b1) + 2, int(c.x0):int(np.ceil(c.x1))].any(1))
                if len(q): h.append(q[-1] - q[0] + 1)
        if len(h) >= 12: H[i] = (float(np.median(h)), len(h))
    base = [h for i, (h, n) in H.items() if .88 < w.blocks[i].em / w.body < 1.13 for _ in range(n)]
    if not base: return
    m = float(np.median(base))
    for i, (h, n) in H.items():
        b = w.blocks[i]
        if not .88 < b.em / w.body < 1.13 and .93 < h / m < 1.07:
            b.em = w.body
            for l in b.lines: l.em = w.body

def _splits(works, f):
    """한국어 문서가 줄 끝에서 낱말을 끊는지 본다. 끊는 문서는 줄 처음과 끝의 토막이 줄 안의 낱말보다 짧다."""
    if f is not None and f > .1: return f < .8
    edge = []; mid = []
    for w in works:
        for b in w.blocks:
            if b.role != 'body' or len(b.lines) < 3: continue
            for l in b.lines[1:-1]:
                if l.latin or len(l.cells) < 8: continue
                k = [0] + [i for i, c in enumerate(l.cells) if i and c.space] + [len(l.cells)]; n = [q - p for p, q in zip(k, k[1:])]
                if len(n) > 3: edge += [n[0], n[-1]]; mid += n[1:-1]
    if len(mid) < 60: return True
    return float(np.mean(np.minimum(edge, 8)) / np.mean(np.minimum(mid, 8))) < .95

def _columns(w, v):
    """본문 단의 왼쪽·오른쪽 끝(글틀 좌표). 덩어리마다 같은 단 이웃에서 구한다."""
    W = w.shape[1]; R = []
    for b in w.blocks:
        if b.role in ('atomic', 'drop') or not b.lines: R.append(None); continue
        q = rbox(b.crop, W) if b.vertical else b.crop
        R.append((q[0] + min(l.x0 for l in b.lines), q[1], q[0] + max(l.x1 for l in b.lines), q[3], q[0]))
    out = []
    for i, b in enumerate(w.blocks):
        if R[i] is None: out.append(None); continue
        a = R[i]; xs = [a]
        for j, c in enumerate(w.blocks):
            if j == i or R[j] is None or c.vertical != b.vertical or c.role != 'body': continue
            q = R[j]; ov = min(a[2], q[2]) - max(a[0], q[0])
            if ov > .6 * min(a[2] - a[0], q[2] - q[0]) and q[2] - q[0] > .8 * (a[2] - a[0]): xs.append(q)
        # 다른 단을 가로지르는 넓은 덩어리는 기준에서 뺀다
        ws = [x[2] - x[0] for x in xs]; m = np.median(ws); xs = [x for x in xs if x[2] - x[0] <= 1.35 * max(m, a[2] - a[0])]
        out.append((min(x[0] for x in xs), max(x[2] for x in xs)))
    return out, R

def hyphen(a, b, words):
    """줄 끝 붙임표가 낱말을 끊느라 생긴 것이면 참. 문서 안에 붙임표째 쓰인 적이 있으면 남긴다."""
    s = lambda l: ''.join((' ' if c.space else '') + c.text for c in l.cells)
    p, q = s(a).split()[-1:], s(b).split()[:1]
    if not p or not q: return False
    n = lambda x: x.strip('.,;:!?()[]“”"’‘').lower()
    h = n(p[0] + q[0]); return not (h in words or (not q[0][:1].islower()))

def near(a, b, w):
    """같은 단에서 바로 이어지는 덩어리인가. 그렇다면 영역 모형이 문단을 나눈 것이다."""
    if a[0] is not w: return False
    p, q = a[1], b
    W = w.shape[1]; f = (lambda c: rbox(c, W)) if b.vertical else (lambda c: c)
    p, q = f(p.box), f(q.box)
    return min(p[2], q[2]) - max(p[0], q[0]) > .5 * min(p[2] - p[0], q[2] - q[0]) and -.6 * b.em < q[1] - p[3] < 2.5 * b.em

NOSTART = (M.CLOSE, M.STOP, M.DOT, M.SMALL, M.BAR)
def _put(can, im, x, y):
    x, y = int(round(x)), int(round(y)); h, w = im.shape; a, b, c, d = max(0, y), min(can.shape[0], y + h), max(0, x), min(can.shape[1], x + w)
    if b > a and d > c: s = can[a:b, c:d]; np.minimum(s, im[a - y:b - y, c - x:d - x], out=s)

def _trim(im, thr=225):
    m = im < thr; r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return (int(r[0]), int(r[-1]) + 1, int(c[0]), int(c[-1]) + 1) if len(r) else None

def side_marks(big, l, s, em):
    """본문 띠 밖의 루비와 곁점을 글자 단위로 나눈다. (가운데 x, 가운데 y, 바로 세운 조각)"""
    out = []
    for a, b in ((l.y0, l.b0), (l.b1, l.y1)):
        a, b = int(max(0, a * s)), int(min(big.shape[0], b * s))
        if b - a < .12 * em: continue
        z = big[a:b]; m = z < 200; R = T.runs(m.any(0))
        if not R: continue
        r = np.flatnonzero(m.any(1)); hh = min(.6 * em, max(.3 * em, r[-1] + 1 - r[0]))
        for i, j in T._groups_dp([(int(p), int(q)) for p, q in R], hh, .95):
            x0, x1 = R[i][0], R[j - 1][1]; t = _trim(z[:, x0:x1])
            if not t: continue
            g = z[max(0, t[0] - 1):t[1] + 1, max(0, x0 - 1):x1 + 1]; cy = a + (t[0] + t[1]) / 2
            keep = (t[1] - t[0]) < .16 * em and x1 - x0 > .3 * em                     # 곁줄은 그대로 둔다
            out.append(((x0 + x1) / 2, cy, g if keep else np.rot90(g, -1)))
    return out

def ruby_moves(ink, b):
    """줄이나 칸의 경계에 걸려 갈라질 루비를 글자째 떼어 제 칸에 붙인다. {(줄, 칸): [(잉크 지도, x0, y0)]}와 떼어 낸 잉크."""
    e = b.em; n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); out = {}; gone = np.zeros(ink.shape, bool)
    X0, Y0 = st[:, 0], st[:, 1]; X1, Y1 = X0 + st[:, 2], Y0 + st[:, 3]; cy = (Y0 + Y1) / 2; ok = np.maximum(st[:, 2], st[:, 3]) < .62 * e; ok[0] = False
    for q, l in enumerate(b.lines):
        cs = l.cells; top = b.lines[q - 1].b1 if q else 0
        if not cs or any(c.box for c in cs): continue
        z = np.flatnonzero(ok & (cy > top) & (cy < l.b0) & (Y1 <= l.b0 + .1 * e))
        near = {k for k in z if l.b0 - Y1[k] < Y0[k] - top or not q}; more = True
        while more:                                          # 탁점처럼 앞줄에 더 가까운 점도 제 글자에 바싹 붙어 있으면 함께 간다
            add = {k for k in z if k not in near and any(st[j, 4] > st[k, 4] and max(X0[j] - X1[k], X0[k] - X1[j], 0) + max(Y0[j] - Y1[k], Y0[k] - Y1[j], 0) < .1 * e for j in near)}
            near |= add; more = bool(add)
        if not near: continue
        ks = np.array(sorted(near)); a, d = Y0[ks].min(), Y1[ks].max(); m = np.isin(lab[a:d], ks); hh = d - a
        if not .2 * e < hh < .75 * e: continue
        R = [(int(i), int(j)) for i, j in T.runs(m.any(0))]
        for i, j in T._groups_dp(R, min(.6 * e, max(.3 * e, hh)), .95):
            x0, x1 = R[i][0], R[j - 1][1]; mid = (x0 + x1) / 2
            k = next((k for k, c in enumerate(cs) if c.cut0 <= mid < c.cut1), None)
            if k is None: continue
            y = np.flatnonzero(m[:, x0:x1].any(1)) + a
            if y[0] >= l.y0 and x0 >= cs[k].cut0 and x1 <= cs[k].cut1: continue
            u = m[y[0] - a:y[-1] + 1 - a, x0:x1]; out.setdefault((q, k), []).append((u, x0, int(y[0]))); gone[y[0]:y[-1] + 1, x0:x1] |= u
    return out, gone

def upright(big, l, c, s, em, mid, marks, centred):
    """세로쓰기 글틀의 칸 하나를 가로쓰기 칸으로 바꾼다. 조각, 칸 폭, 왼쪽 여백, 위, 아래를 돌려준다."""
    x0, x1 = int(round(c.cut0 * s)), int(round(c.cut1 * s)); y0, y1 = int(max(0, l.b0 * s - 1)), int(min(big.shape[0], l.b1 * s + 1))
    z = big[y0:y1, max(0, x0):x1]; t = _trim(z)
    if not t: return None
    x0 = max(0, x0); g = z[max(0, t[0] - 1):t[1] + 1, max(0, t[2] - 1):t[3] + 1]; w, h = t[3] - t[2], t[1] - t[0]
    dy = y0 + (t[0] + t[1]) / 2 - mid; ink = x0 + (t[2] + t[3]) / 2; k = c.kind; box = em
    S = int(4 * em); O = S // 2; can = np.full((S, S + int(w)), 255, np.uint8); O2 = can.shape[1] // 2
    if k in (M.OPEN, M.CLOSE, M.BAR, M.LATIN): box = w; _put(can, g, O2 - g.shape[1] / 2, O + dy - g.shape[0] / 2)
    else:
        u = np.rot90(g, -1); uh, uw = u.shape; cx, cy = -dy, 0.0
        if k == M.STOP:
            if centred: box = .5 * em; cx = 0
            else: box = uw; cx = 0; cy = .40 * em - uh / 2
        elif k == M.DOT: box = .45 * em; cx = 0
        elif k == M.SMALL and cx > .045 * em: cx = 0; cy = .39 * em - uh / 2
        _put(can, u, O2 + cx - uw / 2, O + cy - uh / 2)
    for mx, my, im in marks: _put(can, im, O2 + mx - ink - im.shape[1] / 2, O + my - mid - im.shape[0] / 2)
    t = _trim(can); a, b, p, q = max(0, t[0] - 1), t[1] + 1, max(0, t[2] - 1), t[3] + 1
    return can[a:b, p:q], float(box), float(O2 - box / 2 - p), float(O - a), float(b - O)

GB = {M.OPEN: .32, M.CLOSE: .05, M.STOP: .05, M.DOT: 0, M.BAR: .05, M.LATIN: .14}     # 가로로 바꿀 때 칸 앞 간격
GA = {M.OPEN: .05, M.CLOSE: .32, M.STOP: .42, M.DOT: 0, M.BAR: .05, M.LATIN: .14}     # 칸 뒤 간격
def turn_gap(p, c):
    """가로로 바꾼 두 칸 사이 간격(em). 원본에서 일부러 띄운 자리는 남긴다."""
    if p.kind == c.kind == M.LATIN: return min(c.gap, .4)
    a, b = GA.get(p.kind, 0), GB.get(c.kind, 0); g = max(a, b)
    if c.kind in (M.CLOSE, M.STOP): g = .05
    if p.kind == M.OPEN: g = .05
    extra = c.gap - max(.28, (.62 if p.kind in (M.CLOSE, M.STOP) else 0) + (.55 if c.kind == M.OPEN else 0))
    return g + min(extra, 1.2) if extra > .3 else g

NOTES = ('after', 'bottom', 'end', 'remove'); KEEP = ('remove', 'keep')

def _dotted(im, em):
    """줄 끝의 쉼표나 마침표가 앞 글자와 한 칸에 묶였는지 본다. 오른쪽 아래에 따로 떨어진 작은 점이 있으면 참."""
    k = im < 150; xs = np.flatnonzero(k.any(0))
    if len(xs) < 2: return False
    j = np.flatnonzero(np.diff(xs) > 1)
    if not len(j) or xs[-1] - xs[0] < .8 * em: return False
    a = xs[j[-1] + 1]; ys = np.flatnonzero(k[:, a:].any(1)); al = np.flatnonzero(k.any(1))
    return bool(xs[-1] - a < .28 * em and ys[-1] - ys[0] < .4 * em and ys[0] > al[0] + .55 * (al[-1] - al[0]))

def compose(works, info, dev: Device, lang, sink=None, direction='keep', footnotes='after', page_numbers='remove', running_heads='remove'):
    """footnotes: after 문단 뒤, bottom 화면 아래, end 문서 끝, remove 빼기. page_numbers, running_heads: keep이면 원본에서 있던 가장자리에 화면마다 붙인다."""
    wide = info.get('wide', 0.0)
    for x, ok in ((direction, ('keep', 'horizontal')), (footnotes, NOTES), (page_numbers, KEEP), (running_heads, KEEP)):
        if x not in ok: raise ValueError(f'{x!r} not in {ok}')
    if footnotes == 'remove':
        for w in works:
            for b in w.blocks: b.role = 'drop' if b.role == 'note' else b.role
    flat = direction == 'horizontal'; v = info['vertical'] and not flat; em = dev.em
    comp = Composer(dev, sink, *_edges(works, dev, page_numbers == 'keep', running_heads == 'keep')); ends = []
    lead = _leading(works); pitch = em * dev.leading
    openp = None; pend = []; joined = 0; stats = Counter()
    words = set()
    for w in works:
        for b in w.blocks:
            for l in b.lines:
                if l.latin and l.cells and l.cells[0].text:
                    words |= {x.strip('.,;:!?()[]“”"’‘').lower() for x in ''.join((' ' if c.space else '') + c.text for c in l.cells).split() if '-' in x[1:-1]}
    centred = lang == 'zh' and flat and _centred(works)
    def flush():
        nonlocal openp, pend
        if footnotes == 'bottom':                            # 각주 번호는 이미 지나온 글에 있으므로 이어지는 문단보다 먼저 자리를 잡는다
            if comp.cur is None or openp: comp.orient(openp['v'] if openp else v)
            for k in pend:
                if k[0] in ('note', 'n2') and k[2] == comp.v: comp.note(k[1])
            pend = [k for k in pend if k[0] not in ('note', 'n2') or k[2] != comp.v]
        if openp: comp.orient(openp['v']); comp.para(openp['p'])
        openp = None
        for k in pend:
            if k[0] == 'pic':
                if comp.cur is None: comp.orient(v)
                comp.pic(k[1])
            else:
                comp.orient(k[2]); 
                if k[0] == 'note' : comp.rule()
                comp.para(k[1])
        if any(k[0] in ('note', 'n2') for k in pend) and comp.cur is not None and not comp.fresh: comp.y += .6 * em      # 각주와 다음 본문을 떼어 놓는다
        pend = []
    for w in works:
        cols, R = _columns(w, w.vertical); pv = w.vertical and not flat
        first_note = True
        seq = list(range(len(w.blocks))); body = [i for i in seq if w.blocks[i].role == 'body']
        if footnotes == 'bottom' and body:                   # 각주 번호는 그 쪽의 글 안에 있으므로, 쪽의 마지막 덩어리를 놓기 전에 각주 자리를 잡는다
            nt = [i for i in seq if w.blocks[i].role == 'note']; seq = [i for i in seq if i not in nt]; k = seq.index(body[-1]); seq[k:k] = nt
        for i in seq:
            b = w.blocks[i]
            if b.role == 'drop': stats['drop'] += 1; continue
            turn = flat and b.vertical; bv = b.vertical and not flat
            other = b.role != 'atomic' and bv != pv and len(b.lines) <= 4
            if b.role == 'atomic' or other or not b.lines or not any(l.cells for l in b.lines):
                if b.gray_z is None or (b.role != 'atomic' and not b.n): continue
                img = b.gray_z.get().copy()
                if img.size == 0: continue
                if not b.lines and b.role != 'atomic' and (img < 200).sum() < .05 * w.body ** 2: b.role = 'drop'; stats['drop'] += 1; continue      # 빈 쪽의 얼룩
                p = Pic(img, em / w.body * 1.08, src=(w.index, b.crop), turn=b.label in ('table', 'chart', 'algorithm'))
                p.before = _before(w, R, i, None, lead, pitch, em) or 0.0
                if openp: pend.append(('pic', p))
                else: comp.orient(comp.v if comp.v is not None and comp.cur is not None else pv); comp.pic(p)
                stats['pic'] += 1; continue
            r = b.em / w.body
            lo, hi = dict(body=(.84, 1.2), title=(1.0, 1.4), caption=(.84, 1.0), note=(.84, .9)).get(b.role, (.84, 1.2))
            r = 1.0 if .88 < r < 1.13 and b.role in ('body', 'title') else float(np.clip(r, lo, hi))
            tem = em * r; s = tem / b.em
            X0, Y0, X1, Y1 = b.crop
            g = _rot(b.gray_z.get(), b.vertical).copy()
            h0, w0 = g.shape; tall = [c for l in b.lines for c in l.cells if c.box]; g1 = g.copy() if tall else g
            for c in tall: g[max(0, c.box[0]):c.box[1], int(c.x0):int(c.x1)] = 255
            moves = {}
            if lang == 'ja' and not turn:
                inkr = _rot(b.ink_z.get(), b.vertical); moves, gone = ruby_moves(inkr, b)
                if moves:
                    K5 = np.ones((5, 5), np.uint8); g0 = g; g = g.copy(); g[(cv2.dilate(gone.astype(np.uint8), K5) > 0) & ~(cv2.dilate((inkr & ~gone).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)] = 255
            big = cv2.resize(g, (max(1, round(w0 * s)), max(1, round(h0 * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            ox = R[i][4]; L, Rr = cols[i][0] - ox, cols[i][1] - ox
            bl, br = min(l.x0 for l in b.lines), max(l.x1 for l in b.lines); e = b.em
            slack = [br - l.x1 for l in b.lines[:-1]]; ragged = len(slack) >= 2 and np.median(slack) > .5 * e
            full = lambda l: (Rr if len(b.lines) == 1 else br) - l.x1 < (4.5 * e if ragged or (lang == 'en') else 1.6 * e)
            cl, cr = L, Rr; width = cr - cl
            align = 'justify'
            mids = [abs((l.x0 - cl) - (cr - l.x1)) for l in b.lines]
            if b.role in ('title', 'caption') or len(b.lines) <= 3:
                if max(mids) < 1.0 * e and min(l.x0 - cl for l in b.lines) > 1.8 * e: align = 'center'
            # 문단 나누기
            x0s = np.array([l.x0 for l in b.lines]); 
            for q, l in enumerate(b.lines):                  # 여는 괄호의 빈 반각은 들여쓰기가 아니다
                c = l.cells[0] if l.cells else None
                if c and ((c.text[:1] in T.NO_END and c.text) or (not c.text and c.x1 - c.x0 < .45 * e and len(l.cells) > 1 and l.cells[1].gap < .2)) and c.text[:1] not in '([': x0s[q] -= .45 * e
            base = float(np.median(x0s[1:])) if len(x0s) > 2 else float(x0s.min()) if len(x0s) > 1 else bl
            if len(x0s) == 2 and x0s[1] - x0s[0] > .6 * e and full(b.lines[0]): base = float(x0s[1])      # 두 줄짜리 내어쓰기
            paras = []; cur = []; own = float(np.median([_step(b, k) for k in range(1, len(b.lines))])) if len(b.lines) > 3 else 0.0
            for k, l in enumerate(b.lines):
                new = k == 0
                if k:
                    p = b.lines[k - 1]; ind = x0s[k] - base
                    if align == 'center' or b.role == 'title': new = False
                    elif ind > .65 * e and x0s[k - 1] - base < .65 * e: new = True
                    elif ind < -.6 * e: new = True                       # 내어쓰기
                    elif not full(p) : new = True
                    elif len(b.lines) > 3 and min(p.x1 - p.x0, l.x1 - l.x0) > 3 * e and _step(b, k) - max(own, lead(w, b) * e) > .5 * lead(w, b) * e: new = True      # 빈 줄로 나눈 문단
                    elif k == 1 and x0s[0] - x0s[1] > .65 * e and br - p.x1 > e: new = True
                if new and cur: paras.append(cur); cur = []
                cur.append(l)
            paras.append(cur); paras = [[l for l in q if l.cells] for q in paras]; paras = [q for q in paras if q]
            for k, ls in enumerate(paras):
                left = 0.0; first = 0.0
                body0 = float(np.median([l.x0 for l in ls[1:]])) if len(ls) > 1 else base if len(b.lines) > 1 and ls[0].x0 - base > .6 * e else ls[0].x0
                if align != 'center':
                    li = (body0 - cl) / e
                    left = min(2.0, li) * tem if li > .7 else 0.0
                    fi = (ls[0].x0 - body0) / e
                    if len(ls) == 1 and k == 0 and len(b.lines) == 1 and .7 < li < 2.4: left, first = 0.0, li * tem
                    elif abs(fi) > .4: first = float(np.clip(fi, -3 if left or fi < 0 else 0, 2.2)) * tem
                    if first < 0 and left < -first: left = -first
                gl = []
                for q, l in enumerate(ls):
                    a, bb = l.ref; side = side_marks(big, l, s, tem) if turn else []
                    for n, c in enumerate(l.cells):
                        cx0, cx1 = int(round(c.cut0 * s)), int(round(c.cut1 * s)); y0, y1 = int(max(0, l.y0 * s - 1)), int(min(big.shape[0], l.y1 * s + 1))
                        cs = 1.0
                        if c.box:
                            y0, y1 = int(max(0, c.box[0] * s)), int(min(big.shape[0], c.box[1] * s)); cs = min(1.0, 1.5 * tem / max(1, y1 - y0))
                        im = big[y0:y1, max(0, cx0):cx1]
                        if c.box: z = g1[max(0, c.box[0]):c.box[1], max(0, int(c.cut0)):int(c.cut1)]; im = cv2.resize(z, (max(1, int(z.shape[1] * s)), max(1, int(z.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
                        if cs < 1 and im.size: im = cv2.resize(im, (max(1, int(im.shape[1] * cs)), max(1, int(im.shape[0] * cs))), interpolation=cv2.INTER_AREA)
                        ys = np.flatnonzero((im < 225).any(1)); xs = np.flatnonzero((im < 225).any(0))
                        if not len(ys): ys = np.flatnonzero((im < 252).any(1)); xs = np.flatnonzero((im < 252).any(0))      # 아주 흐린 점
                        if not len(ys): stats['empty'] += 1; continue
                        if turn and c.box: im = np.rot90(im, -1); ys = np.flatnonzero((im < 225).any(1)); xs = np.flatnonzero((im < 225).any(0))
                        c.used = True; xm = None
                        t0, t1 = max(0, ys[0] - 1), min(im.shape[0], ys[-1] + 2); u0, u1 = max(0, xs[0] - 1), min(im.shape[1], xs[-1] + 2)
                        cy = (a * (c.x0 + c.x1) / 2 + bb) * s - y0 if not c.box else im.shape[0] / 2
                        for u, mx, my in moves.get((b.lines.index(l), l.cells.index(c)), ()):
                            u = np.pad(u, 2); z = np.full(u.shape, 255, np.uint8); ya, xa = max(0, 2 - my), max(0, 2 - mx); v_ = g0[max(0, my - 2):my - 2 + u.shape[0], max(0, mx - 2):mx - 2 + u.shape[1]]
                            z[ya:ya + v_.shape[0], xa:xa + v_.shape[1]] = v_; z[cv2.dilate(u.astype(np.uint8), K5) == 0] = 255
                            z = cv2.resize(z, (max(1, round(z.shape[1] * s)), max(1, round(z.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
                            px, py = round((mx - 2) * s) - max(0, cx0), round((my - 2) * s) - y0
                            q0, q1, q2, q3 = max(0, -py), max(0, py + z.shape[0] - im.shape[0]), max(0, -px), max(0, px + z.shape[1] - im.shape[1])
                            im = np.pad(im, ((q0, q1), (q2, q3)), constant_values=255); cx0 = max(0, cx0) - q2; y0 -= q0; cy += q0; xs = xs + q2; xm = xm + q2 if xm is not None else xs
                            v_ = im[py + q0:py + q0 + z.shape[0], px + q2:px + q2 + z.shape[1]]; np.minimum(v_, z, out=v_)
                            ys = np.flatnonzero((im < 225).any(1)); xs = np.flatnonzero((im < 225).any(0)); t0, t1 = max(0, ys[0] - 1), min(im.shape[0], ys[-1] + 2); u0, u1 = max(0, xs[0] - 1), min(im.shape[1], xs[-1] + 2)
                        if xm is None: xm = xs
                        gap = min(c.gap, 1.25) if c.gap > 1 or c.space else min(c.gap, .62)
                        if c.space and lang in ('ko', 'en'): gap = float(np.clip(gap, .22 + wide, .42 + wide + (.15 if b.role == 'title' else 0) if lang == 'ko' else .34))
                        sp, br_, so = c.space, c.brk, getattr(c, 'soft', False)
                        if turn and not c.box:
                            U = upright(big, l, c, s, tem, cy + y0, [z for z in side if c.cut0 * s <= z[0] < c.cut1 * s], centred)
                            if U is None: stats['empty'] += 1; continue
                            gap = turn_gap(l.cells[n - 1], c) if n else 0
                        if n == 0 and gl:
                            br_ = True; so = False
                            if c.text and (c.text[0] in T.NO_START): br_ = False
                            pt = gl[-1].text[-1:]
                            if pt and pt in T.NO_END: br_ = False
                            lat = l.latin or ls[q - 1].latin or bool(pt and c.text and not T.is_cjk(pt) and not T.is_cjk(c.text[0]))
                            if pt in ('-', '\u2010', '\xad') and c.text and lat and hyphen(ls[q - 1], l, words): gl[-1].hide = True
                            if lang == 'ko' or lang == 'en' or lat:
                                stop = gl[-1].src[3].kind == M.STOP or lang == 'ko' and _dotted(gl[-1].img, tem)
                                es = ls[q - 1].end_space if info['end_space'] is not None else None
                                sp = True if es is None else bool(es) or lat
                                if es is None and info['split'] and not c.text and not lat and not (stop or gl[-1].src[3].kind == c.kind == M.LATIN): sp = False      # 낱말 경계인지 알 수 없는 자리는 반쯤만 띄운다
                                gap = wide + (.42 if sp and lang == 'ko' and stop else .28 if sp else .13 if info['split'] and es is None else .06); so = not sp
                                if pt and pt in '-‐': sp, gap = False, .03
                            else: gap = .07
                            if turn: gap = turn_gap(ls[q - 1].cells[-1], T.Cell(0, 0, 0, 0, kind=c.kind)); br_ = not (c.kind in NOSTART or ls[q - 1].cells[-1].kind == M.OPEN)
                        if lang == 'ko' and not c.text and n and not sp and br_:
                            so = True                    # 좁은 조각 사이는 한 글자가 갈린 자리일 수 있어 끊지 않는다
                            pc = l.cells[n - 1]
                            if c.gap < .3 and min(c.x1 - c.x0, pc.x1 - pc.x0) < .5 * l.em and M.OTHER == c.kind == pc.kind: br_ = False
                        if turn and not c.box: gl.append(Glyph(U[0], U[1], U[2], U[3], U[4], gap * tem, sp, br_, so, (w.index, i, l, c), c.text)); continue
                        gl.append(Glyph(im[t0:t1, u0:u1], float(xm[-1] - xm[0] + 1), float(xm[0] - u0), float(cy - t0), float(t1 - cy), gap * tem, sp, br_, so,
                                        (w.index, i, l, c), c.text))
                if not gl: continue
                al = align
                if align == 'center' and b.role == 'body' and len(ls) == 1 and sum(g.adv + g.gap for g in gl) > (dev.h if bv else dev.w) - 2 * dev.margin:       # 화면에서 두 줄이 되면 가운데 글로 두지 않는다
                    al = 'justify'; left = min(2.0, (ls[0].x0 - cl) / e) * tem
                P = Para(gl, tem, al, first, left, role=b.role); P.last_full = full(ls[-1]) and align != 'center'; P.b = b
                ls = [l for l in ls if l.cells]; P.tail = ls[-1].cells[-1].kind
                if k == 0: gap = _before(w, R, i, ls[0], lead, pitch, em)
                else: q = next(n for n, l in enumerate(b.lines) if l is ls[0]); gap = 0.0 if ls[0].x1 - ls[0].x0 < e else _scaled(_step(b, q) - max(own, lead(w, b) * e), lead(w, b) * e, pitch)
                P.before = (.75 if b.role == 'title' else .55 if b.role in ('caption', 'note') else 0) * em if gap is None else gap
                if b.role == 'note' and first_note: P.before = 0       # 첫 각주 앞은 선이 띄운다
                if b.role == 'note':
                    if footnotes == 'end': ends.append((P, bv)); stats['para'] += 1; continue
                    pend.append(('note' if first_note else 'n2', P, bv)); first_note = False
                    if not openp: flush()
                    continue
                if b.role == 'caption' and openp: pend.append(('cap', P, bv)); continue
                edge = (R[i][4] + ls[-1].x1, 4.5 * e if ragged or lang == 'en' else 1.6 * e)
                if b.role == 'body':
                    if k == 0 and openp and not (near(openp['b'], b, w) and R[i][2] - openp['edge'][0] > openp['edge'][1]) and not (near(openp['b'], b, w) and gap and gap > .4 * pitch) and openp['p'].last_full and (openp['ind'] or not near(openp['b'], b, w)) and openp['v'] == bv and openp['p'].role == 'body' and first <= .3 * tem and abs(tem - openp['p'].em) < 1 and align != 'center' and abs(left - openp['p'].left) < .8 * tem:
                        pp = openp['p']; g0 = gl[0]; pt = pp.glyphs[-1].text[-1:]
                        g0.gap = (.28 + wide if lang in ('ko', 'en') else .07) * tem; g0.space = lang in ('ko', 'en'); g0.brk = not (g0.text and g0.text[0] in T.NO_START); g0.soft = False
                        if turn: g0.gap = turn_gap(T.Cell(0, 0, 0, 0, kind=pp.tail), T.Cell(0, 0, 0, 0, kind=ls[0].cells[0].kind)) * tem
                        pp.tail = P.tail
                        if pt == '-': g0.gap = .03 * tem; g0.space = False
                        pp.glyphs += gl; pp.last_full = P.last_full; joined += 1
                        openp['b'] = (w, b); openp['edge'] = edge
                    else: flush(); openp = dict(p=P, v=bv, b=(w, b), edge=edge, ind=first > .3 * tem)
                    if not openp['p'].last_full: flush()
                else:
                    flush(); comp.orient(bv); comp.para(P)
                stats['para'] += 1
    flush()
    if ends:
        comp.drain(); comp.flush()
        for p, bv in ends: comp.orient(bv); comp.para(p)
    comp.drain(); comp.flush(); stats['joined'] = joined
    stats.update(audit(works))
    return comp.pages, stats

def _y(b, l): return l.ref[0] * (l.x0 + l.x1) / 2 + l.ref[1]
def _step(b, k): return _y(b, b.lines[k]) - _y(b, b.lines[k - 1])

def _leading(works):
    """원본의 줄 간격(글자 크기의 배수). 쪽마다 재고, 줄이 적은 쪽은 문서의 값을 쓴다. 각주는 따로 잰다."""
    A = {}
    for w in works:
        for b in w.blocks:
            if b.role in ('body', 'note') and b.lines:
                A.setdefault((b.role == 'note', w.index), []).extend(z for z in (_step(b, k) / b.em for k in range(1, len(b.lines))) if .9 < z < 3.2)
    D = {n: float(np.median(z)) if len(z) > 3 else None for n in (False, True) for z in [[x for (m, _), v in A.items() if m == n for x in v]]}
    body = D[False] or 1.6; note = D[True] or min(body, 1.4)
    def lead(w, b):
        n = b.role == 'note'; z = A.get((n, w.index), [])
        return float(np.median(z)) if len(z) >= 8 else note if n else body
    return lead

def _scaled(extra, unit, pitch):
    """원본에서 줄 간격보다 더 벌어진 만큼을 화면의 줄 간격에 맞춘 크기로 바꾼다. 재는 오차는 버리고, 두 줄까지만 둔다."""
    r = extra / unit
    return 0.0 if r < .15 else min(2.0, r) * pitch

def _before(w, R, i, line, lead, pitch, em):
    """원본에서 바로 위에 있던 덩어리와의 간격. 바로 위가 읽는 순서로도 바로 앞일 때만 안다. 모르면 None."""
    b = w.blocks[i]; W = w.shape[1]
    def box(j): return R[j][:4] if R[j] else rbox(w.blocks[j].crop, W) if b.vertical else w.blocks[j].crop
    pr = [j for j in range(i) if w.blocks[j].role != 'drop' and (w.blocks[j].role != 'note' or b.role == 'note') and hasattr(w.blocks[j], 'crop')]
    if not pr: return None
    q = pr[-1]; p = w.blocks[q]; me, up = box(i), box(q)
    if p.role != 'atomic' and (p.vertical != b.vertical or not p.lines): return None
    ov = lambda a, c: min(a[2], c[2]) - max(a[0], c[0]) > .3 * min(a[2] - a[0], c[2] - c[0])
    if not ov(me, up) or up[1] >= me[1]: return None
    if any(ov(me, box(j)) and up[1] < box(j)[1] < me[1] for j in range(len(w.blocks)) if j not in (i, q) and w.blocks[j].role != 'drop' and w.blocks[j].gray_z is not None): return None
    unit = lead(w, b) * (b.em if b.role == 'note' and b.em else w.body)
    if line is not None and p.role != 'atomic':
        want = (lead(w, p) * p.em + lead(w, b) * b.em) / 2
        return _scaled(R[i][1] + _y(b, line) - R[q][1] - _y(p, p.lines[-1]) - want, unit, pitch)
    top = R[i][1] + line.b0 if line is not None else me[1]; bot = up[3] if p.role == 'atomic' else R[q][1] + p.lines[-1].b1
    gap = max(0.0, top - bot) / unit * pitch - (pitch - em) / 2 - (.45 * em if line is not None else 0)       # 그림 아래에는 이미 .45em이 있다
    return float(np.clip(gap, 0, 2 * pitch))

def _smudge(g, em):
    """글자가 아니라 스캔 얼룩인가. 글자 크기의 획이 적고 티끌이 대부분이면 얼룩이다."""
    s = cv2.connectedComponentsWithStats((g < 128).astype(np.uint8), connectivity=8)[2][1:]
    if not len(s): return True
    w, h = (s[:, 0] + s[:, 2]).max() - s[:, 0].min(), (s[:, 1] + s[:, 3]).max() - s[:, 1].min()
    big = np.maximum(s[:, 2], s[:, 3]) >= .45 * min(w, h, em)
    return bool(s[big, 4].sum() < .4 * s[:, 4].sum() and (s[:, 4] < .004 * em * em).mean() > .6)

def _edges(works, dev, numbers, heads):
    """쪽 번호와 장 이름을 모아 화면 가장자리에 그릴 준비를 한다. 비워 둘 폭과 그리는 함수를 돌려준다."""
    none = (0, 0, 0, 0), None
    if not (numbers or heads): return none
    em = dev.em; m = dev.margin; seen = [(w.index, (b.box[1] + b.box[3]) / 2 / w.shape[0]) for w in works for b in w.blocks if b.role == 'drop' and b.label in ('header', 'footer', 'number')]
    items = {}
    for w in works:
        tx = [b.box for b in w.blocks if b.role != 'drop']
        if not tx: continue
        x0, y0, x1, y1 = min(t[0] for t in tx), min(t[1] for t in tx), max(t[2] for t in tx), max(t[3] for t in tx); e = w.body
        for b in w.blocks:
            if b.role != 'drop' or getattr(b, 'gray_z', None) is None or not b.n: continue
            if b.label not in ('header', 'footer', 'number'):              # 모형이 이름 붙이지 않은 여백의 글은 다른 쪽의 같은 높이에 장 이름이나 쪽 번호가 있을 때만 믿는다
                if b.label in ('orphan', 'footnote', 'vision_footnote') or not any(j != w.index and abs(y - (b.box[1] + b.box[3]) / 2 / w.shape[0]) * w.shape[0] < .6 * e for j, y in seen): continue
            X0, Y0 = b.crop[:2]; g = b.gray_z.get()
            if _smudge(g, e): continue
            up = g.shape[0] > 2 * g.shape[1]; ink = b.ink_z.get(); R = T.runs(ink.any(1 if up else 0)); parts = []
            for p, q in R:
                if parts and p - parts[-1][1] < 2 * e: parts[-1][1] = q
                else: parts.append([p, q])
            if b.label != 'number' and len(parts) > 1:                     # 장 이름과 쪽 번호가 한 상자에 든 것은 바깥쪽의 짧은 조각을 번호로 본다
                L = (Y0, w.shape[0]) if up else (X0, w.shape[1]); c = [(min(L[0] + p, L[1] - L[0] - q), n) for n, (p, q) in enumerate(parts) if n in (0, len(parts) - 1) and q - p < 2.6 * e]
                num = min(c)[1] if c else -1
            else: num = 0 if b.label == 'number' or b.label not in ('header', 'footer') and parts and parts[0][1] - parts[0][0] < 2.6 * e else -1
            for n, (p, q) in enumerate(parts):
                if not (numbers if n == num or b.label == 'number' else heads): continue
                s = g[p:q] if up else g[:, p:q]; k = _trim(s)
                if not k or max(k[1] - k[0], k[3] - k[2]) < .3 * e: continue
                s = s[k[0]:k[1], k[2]:k[3]]; cx, cy = X0 + k[2] + (0 if up else p) + s.shape[1] / 2, Y0 + k[0] + (p if up else 0) + s.shape[0] / 2
                side = min((cy - y0, 0), (x1 - cx, 1), (y1 - cy, 2), (cx - x0, 3))[1]
                if s.shape[0 if side in (0, 2) else 1] > 2.4 * e: continue      # 가장자리에서 안쪽으로 두툼한 것은 색인용 쪽지다
                f = min(.85 * em / e, 1.6 * em / max(1, min(s.shape)))
                im = cv2.resize(s, (max(1, round(s.shape[1] * f)), max(1, round(s.shape[0] * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
                pos = (cx - x0) / max(1, x1 - x0) if side in (0, 2) else (cy - y0) / max(1, y1 - y0)
                items.setdefault(w.index, []).append((side, float(np.clip(pos, 0, 1)), im))
    if not items: return none
    thick = [0, 0, 0, 0]
    for v in items.values():
        for side, _, im in v: thick[side] = max(thick[side], im.shape[0 if side in (0, 2) else 1])
    pad = int(.8 * em); inset = tuple(t and t + pad for t in thick)
    def draw(full, index):
        for side in range(4):
            z = sorted((x for x in items.get(index, []) if x[0] == side), key=lambda x: x[1]); ax = 1 if side in (0, 2) else 0
            if not z: continue
            room = full.shape[ax] - 2 * m; gapw = .8 * em; ims = [x[2] for x in z]; tot = sum(i.shape[ax] for i in ims) + gapw * (len(ims) - 1)
            if tot > room: k = room / tot; ims = [cv2.resize(i, (max(1, int(i.shape[1] * k)), max(1, int(i.shape[0] * k))), interpolation=cv2.INTER_AREA) for i in ims]
            at = []
            for (_, pos, _), i in zip(z, ims): n = i.shape[ax]; at.append(max(m + pos * room - n / 2, at[-1][1] + gapw if at else m)); at[-1] = (at[-1], at[-1] + n)
            lim = m + room
            for n in range(len(at) - 1, -1, -1):
                a, c = at[n]; d = max(0, c - lim); at[n] = (a - d, c - d); lim = a - d - gapw
            for (a, _), i in zip(at, ims):
                t = i.shape[1 - ax]; near_ = m if side in (0, 3) else full.shape[1 - ax] - m - t
                _put(full, i, a if ax else near_, near_ if ax else a)
    return inset, draw

def _centred(works):
    """구두점을 칸 가운데 두는 조판(대만, 홍콩)인가."""
    r = []
    for w in works:
        for b in w.blocks:
            if not b.vertical or not b.lines: continue
            ink = _rot(b.ink_z.get(), True)
            for l in b.lines:
                for c in l.cells:
                    if c.kind != M.STOP: continue
                    q = np.flatnonzero(ink[int(l.b0):int(l.b1), int(c.x0):int(np.ceil(c.x1))].any(1))
                    if len(q): r.append((l.b0 + (q[0] + q[-1]) / 2 - l.ref[0] * c.x0 - l.ref[1]) / b.em)
    return len(r) > 5 and np.median(r) > -.15

def audit(works):
    """잉크 검산. 글과 도판으로 간 잉크, 뺀 잉크, 잃은 잉크를 화소 수로 센다."""
    t = Counter()
    for w in works:
        px = w.st[:, 4].astype(np.int64); t['px_faint'] += w.audit.get('faint', 0)
        for k, n in ((-1, 'px_orphan'), (-2, 'px_speck'), (-3, 'px_rule')): t[n] += int(px[1:][w.own[1:] == k].sum())
        for i, b in enumerate(w.blocks):
            n = int(px[w.own == i].sum())
            if b.role == 'drop': t['px_drop'] += n; continue
            if b.role == 'atomic' or not b.lines: t['px_pic'] += n; continue
            ink = _rot(b.ink_z.get(), b.vertical); m = np.zeros(ink.shape, bool); any_ = False
            for l in b.lines:
                for c in l.cells:
                    if getattr(c, 'used', False): m[max(0, int(l.y0 if not c.box else c.box[0])):int(np.ceil(l.y1 if not c.box else c.box[1])), max(0, int(c.cut0)):int(np.ceil(c.cut1))] = True; any_ = True
            if not any_: t['px_pic'] += n; continue
            for l in b.lines:
                for y0, y1, x0, x1 in getattr(l, 'dust', []): t['px_dust'] += int((ink & ~m)[y0:y1, x0:x1].sum()); m[y0:y1, x0:x1] = True
            t['px_text'] += n; t['px_lost'] += int((ink & ~m).sum())
    return t
