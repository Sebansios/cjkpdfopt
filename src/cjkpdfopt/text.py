"""글 덩어리를 줄과 글자 칸으로 나눈다.

모든 좌표는 '글틀'에서 다룬다. 가로쓰기는 그대로이고 세로쓰기는 쪽을 반시계로 90도 돌린 것이라
글은 늘 왼쪽에서 오른쪽, 줄은 위에서 아래로 간다. 루비는 두 경우 모두 줄 위쪽에 온다.
글자를 인식하지 않는다. 필요한 것은 '여기서 줄을 바꿔도 되는가'뿐이다.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2, numpy as np
from . import marks as M

NO_START = set("、。，．,.!?！？:;：；)]}）］｝〕〉》」』】〙〗〟’”»ヽヾゝゞ々ー—…‥・·~〜～%％ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ")
CUT = .3                                                         # 글자 상자 경계에서 빈 골을 찾아볼 거리(em)
NO_END = set("([{（［｛〔〈《「『【〘〖〝‘“«")
def is_cjk(c):
    o = ord(c)
    return 0x2E80 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7FF or 0x1100 <= o <= 0x11FF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o or 0xFF00 <= o <= 0xFFEF or 0xE000 <= o <= 0xF8FF or 0x3000 <= o <= 0x303F

@dataclass
class Cell:
    x0: float; x1: float            # 잉크 범위
    cut0: float; cut1: float        # 오려낼 범위. 이웃 칸과 빈틈없이 이어진다
    gap: float = 0.0                # 앞 칸과의 원래 간격(em)
    space: bool = False             # 앞에 낱말 사이 공백
    brk: bool = True                # 앞에서 줄을 바꿔도 된다
    text: str = ''
    big: bool = False
    box: tuple | None = None         # 두 줄에 걸친 큰 글자의 위아래(글틀 좌표)
    kind: int = 0                   # marks의 부류
    bend: float = 0.0               # 곧은 중심선에서 벗어난 만큼. 휘어 찍힌 줄에서 쓴다

@dataclass
class Line:
    y0: float; y1: float            # 루비를 포함한 띠
    b0: float; b1: float            # 본문 글자 띠
    x0: float; x1: float
    em: float
    cells: list = field(default_factory=list)
    ref: tuple = (0.0, 0.0)         # 글자 중심선 y = a*x + b
    latin: bool = False
    end_space: bool | None = None

def runs(v):
    d = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))

def direction_score(ink, em_hint=None):
    """양수면 세로쓰기. 줄 사이 골이 글자 사이 골보다 깊고 넓다는 성질을 쓴다."""
    h, w = ink.shape
    def valley(p, n):
        r = runs(p <= max(1, .004 * n))
        inner = [b - a for a, b in r if a > 0 and b < len(p)]
        return inner
    a, b = valley(ink.sum(1), w), valley(ink.sum(0), h)
    fa, fb = sum(a) / h, sum(b) / w
    return fb - fa

def _core(ink, a, b, em):
    """본줄에 닿아 한 띠가 된 루비나 방점을 본줄 띠에서 덜어 낸다."""
    z = ink[a:b]; n, lab, st, _ = cv2.connectedComponentsWithStats(z.astype(np.uint8), connectivity=8); p = z.sum(1).astype(float); H = b - a; h = int(1.02 * em)
    c = np.r_[0, np.cumsum(p)]; t = int(np.argmax([c[i + h] - c[i] for i in range(H - h + 1)])); out = [a, b]; wide = z.any(0).sum()
    for k, (u, v) in enumerate(((0, t), (t + h, H))):
        if v - u < .15 * em: continue
        sub = lab[u:v]; ids = np.unique(sub[sub > 0])
        if not len(ids): continue
        y0, y1 = st[ids, 1], st[ids, 1] + st[ids, 3]; over = np.minimum(y1, v) - np.maximum(y0, u); own = (over >= .7 * st[ids, 3]) & (np.maximum(st[ids, 2], st[ids, 3]) < .7 * em)
        q = np.bincount(sub.ravel(), minlength=n)[ids]
        if q[own].sum() < .8 * q.sum() or (z[u:v].any(0)).sum() > .4 * wide or own.sum() < 2: continue
        out[k] = a + (int(y1[own].max()) if k == 0 else int(y0[own].min()))
    return out if out[1] - out[0] > .7 * em else (a, b)

def find_lines(ink, em0=None, tol=(.6, 1.45)):
    """글 덩어리 잉크(글틀)를 줄 띠로 나눈다."""
    H, W = ink.shape
    p = ink.sum(1).astype(np.float32)
    if p.max() <= 0: return [], 0
    thr = max(0.5, min(1.5, .002 * W))                           # 한 글자뿐인 마지막 줄의 가는 세로획도 이어져야 한다
    R = [list(r) for r in runs(p > thr)]
    if not R: return [], 0
    hs = np.array([b - a for a, b in R], float)
    wt = np.array([p[a:b].sum() for a, b in R])
    o = np.argsort(hs); c = np.cumsum(wt[o]); em = float(hs[o][np.searchsorted(c, .5 * c[-1])])
    if em0 and (em > tol[1] * em0 or em < tol[0] * em0): em = em0
    # 붙은 줄을 골에서 가른다
    out = []
    for a, b in R:
        st = [(a, b)]
        while st:
            a, b = st.pop()
            if b - a > 1.65 * em:
                n = max(2, round((b - a) / (1.5 * em)))
                k = max(1, int(em / 12)); q = cv2.blur(p[a:b].reshape(-1, 1), (1, 2 * k + 1)).ravel()
                lo, hi = int(.45 * em), int(b - a - .45 * em)
                if hi > lo:
                    c = lo + int(np.argmin(q[lo:hi]))
                    if q[c] < .4 * np.percentile(q, 75):
                        st += [(a, a + c), (a + c, b)]; continue
            out.append([a, b])
    out.sort()
    # 얇은 띠(루비, 방점, 밑줄, 떨어진 획)를 본줄에 붙인다
    main = [b - a >= .62 * em for a, b in out]
    if not any(main): top = max(b - a for a, b in out); main = [b - a >= .62 * top for a, b in out]      # 소문자만 있는 짧은 덩어리. 장음 부호가 제 줄이 되면 안 된다
    bands = []
    for (a, b), m in zip(out, main):
        if not m: continue
        c0, c1 = _core(ink, a, b, em) if 1.2 * em < b - a < 1.75 * em else (a, b); bands.append(dict(y0=a, y1=b, b0=c0, b1=c1))
    # 루비에서 떨어진 탁점처럼 잘게 갈린 띠는, 본줄보다 서로 더 가까우면 한 덩이로 보고 같은 줄에 붙인다
    grp = [[a, b] for a, b in out]
    for i in range(len(out) - 1):
        if main[i] or main[i + 1]: continue
        g = out[i + 1][0] - out[i][1]; lo = grp[i][0] - out[i - 1][1] if i and grp[i][0] == out[i][0] else 1e9
        hi = out[i + 2][0] - out[i + 1][1] if i + 2 < len(out) else 1e9
        if g <= .12 * em and (g < lo or g < hi) and out[i + 1][1] - grp[i][0] < .62 * em:
            u = grp[i][0]
            for k in range(i + 1, -1, -1):
                if out[k][0] < u: break
                grp[k] = [u, out[i + 1][1]]
    strips = []; near = lambda a, b: (min((q for q in bands if q['b0'] >= b - 1), key=lambda q: q['b0'], default=None), max((q for q in bands if q['b1'] <= a + 1), key=lambda q: q['b1'], default=None))
    for (a0, b0), (a, b), m in zip(out, grp, main):
        if m: continue
        below, above = near(a, b); gb = below['b0'] - b if below else 1e9; ga = a - above['b1'] if above else 1e9
        low = b0 - a0 > .38 * em                         # 소문자만 있는 로마자 줄은 낮아도 제 줄이다. 글자마다 하나씩 떨어져 놓인 것은 방점이다
        if low and b0 - a0 < .52 * em:
            z = np.array(runs(ink[a0:b0].any(0))); low = not (len(z) and np.median(z[:, 1] - z[:, 0]) < .55 * em and (len(z) == 1 or np.median(z[1:, 0] - z[:-1, 1]) > .3 * em))
        if min(ga, gb) > (.22 if low else .55) * em: bands.append(dict(y0=a, y1=b, b0=a, b1=b)); bands.sort(key=lambda q: q['b0']); continue
        strips.append((a, b, ga, gb))
    # 두 줄의 한가운데에 놓인 띠는 같은 글 덩어리의 다른 띠가 놓인 쪽을 따른다. 밑줄처럼 얇은 것과 루비, 방점은 따로 센다
    bias = [0, 0]
    for t in (0, 1):
        z = [(ga, gb) for a, b, ga, gb in strips if (b - a < .15 * em) == bool(t)]; up = sum(ga < .55 * em and gb > .8 * em for ga, gb in z); dn = sum(gb < .55 * em and ga > .8 * em for ga, gb in z)
        d = [ga - gb for ga, gb in z if max(ga, gb) <= .8 * em]; bias[t] = 1 if up > 2 * dn else -1 if dn > 2 * up else 0 if len(d) < 3 or abs(np.median(d)) < .03 * em else 1 if np.median(d) < 0 else -1
    for a, b, ga, gb in strips:
        below, above = near(a, b); c = ga - gb - .2 * em * bias[int(b - a < .15 * em)]
        if above is None or below is not None and c >= 0: below['y0'] = min(below['y0'], a)
        else: above['y1'] = max(above['y1'], b)
    L = []
    for i, q in enumerate(bands):
        col = np.flatnonzero(ink[q['b0']:q['b1']].any(0))
        if not len(col): continue
        L.append(Line(q['y0'], q['y1'], q['b0'], q['b1'], float(col[0]), float(col[-1] + 1), em))
    # 띠 바깥 희미한 잉크까지 이웃과 나눠 가진다
    for i, l in enumerate(L):
        l.y0 = 0 if i == 0 else (L[i - 1].y1 + l.y0) / 2 if L[i - 1].y1 < l.y0 else l.y0
        if i: L[i - 1].y1 = l.y0
    if L: L[-1].y1 = H
    return L, em

def tall_heads(L, ink, em):
    """두 줄 높이의 표제자를 찾아 첫 줄 맨 앞의 큰 칸으로 만든다. 줄 번호 → (칸 목록, 지울 범위)."""
    out = {}; skip = -1
    for i in range(len(L) - 1):
        a, b = L[i], L[i + 1]
        if i <= skip or b.b0 - a.b1 > .9 * em: continue
        y0, y1 = int(max(a.b0 - .4 * em, L[i - 1].b1 if i else 0)), int(min(b.b1 + .4 * em, L[i + 2].b0 if i + 2 < len(L) else ink.shape[0])); z = ink[y0:y1]; yb = (a.b1 + b.b0) / 2 - y0
        col = z.any(0); R = []
        for p, q in runs(col):
            if R and p - R[-1][1] < .16 * em and q - R[-1][0] < 2.6 * em: R[-1][1] = q
            else: R.append([p, q])
        cells = []
        for p, q in R:
            rows = z[:, p:q].any(1); y = np.flatnonzero(rows); t, u = y[0], y[-1] + 1
            gap = max((f - e for e, f in runs(~rows[int(max(0, yb - .3 * em)):int(yb + .3 * em)])), default=0)
            k, off = (.12, .65) if cells else (.18, .6)          # 표제자 뒤 괄호 속 글자는 조금 치우쳐 앉는다
            if t > yb - k * em or u < yb + k * em or gap > (.14 if cells or q - p < 1.1 * em else .25) * em or abs((t + u) / 2 - yb) > off * em: break
            if (not cells and (u - t) / em < 1.35) or (q - p) / em > 4: break
            if .6 * em < q - p < .5 * (u - t): break            # 두 줄의 첫 글자가 사이의 루비로 이어져 보인 것
            cells.append(Cell(p, q, p - 1, q + 1, brk=False, box=(y0 + t - 1, y0 + u + 1)))
        if cells:                                              # 첫 글자는 두 줄에 걸친 획이 있어야 한다. 위아래로 놓인 보통 글자 둘을 한 글자로 보지 않는다
            c = cells[0]; q = cv2.connectedComponentsWithStats(z[:, int(c.x0):int(c.x1)].astype(np.uint8), connectivity=8)[2][1:]; t, u = q[:, 1], q[:, 1] + q[:, 3]
            if not ((t < yb - .25 * em) & (u > yb + .25 * em) & (q[:, 2] > .4 * (c.x1 - c.x0)) | (t > yb - .3 * em) & (u < yb + .3 * em) & (q[:, 2] > .8 * (c.x1 - c.x0))).any(): continue
        if not cells or sum(c.x1 - c.x0 for c in cells) > .5 * (max(a.x1, b.x1) - min(a.x0, b.x0)): continue
        for p, q in zip(cells, cells[1:]): q.gap = (q.x0 - p.x1) / em
        out[i] = (cells, (int(a.y0), int(b.y1), cells[-1].x1 + 1)); skip = i + 1
    return out

def glyph_em(line_em, L, ink):
    """줄 띠가 아니라 글자 하나하나의 크기로 잰 값. 글자가 적으면 None."""
    hh = []
    for l in L:
        z = ink[int(l.b0):int(l.b1)]
        for p, q in runs(z.any(0)):
            if .4 * line_em < q - p < 1.15 * line_em: hh.append(max((b - a for a, b in runs(z[:, p:q].any(1))), default=0)); hh[-1] = max(hh[-1], q - p)
    return float(np.percentile(hh, 60)) / .92 if len(hh) >= 8 else None

def true_em(line_em, L, ink):
    """줄 띠가 기울거나 루비가 붙어 부풀었으면 글자 폭으로 크기를 다시 잰다."""
    r = []; hh = []; tilt = []
    for l in L:
        pt = []
        z = ink[int(l.b0):int(l.b1)]
        for p, q in runs(z.any(0)):
            r.append(q - p)
            if .4 * line_em < q - p < 1.15 * line_em: y = np.flatnonzero(z[:, p:q].any(1)); hh.append(y[-1] + 1 - y[0]); pt.append(((p + q) / 2, (y[0] + y[-1]) / 2))
        if len(pt) > 7: x, y = np.array(pt).T; tilt.append(abs(np.polyfit(x, y, 1)[0]) * (x[-1] - x[0]) / line_em)
    r = np.array(r, float)
    if len(r) < 8 or not tilt or np.median(tilt) < .12: return line_em
    f = r[(r > .45 * line_em) & (r < 1.15 * line_em)]
    if len(f) < 8 or f.sum() < .5 * r.sum(): return line_em
    e = float(max(np.percentile(f, 60), np.percentile(hh, 60))) / .92
    return e if e < .85 * line_em else line_em

def _groups_dp(atoms, em, ww=.92, score=None, geo=1.0):
    """획 묶음을 글자로 묶는다. 폭이 한 글자에 가깝고 안쪽 틈이 좁을수록 싸다."""
    n = len(atoms); INF = 1e18
    cand = {(i, j): 0.0 for j in range(1, n + 1) for i in range(j - 1, -1, -1) if j - i == 1 or (j - i < 9 and atoms[j - 1][1] - atoms[i][0] <= max(ww + .2, 1.16 * ww) * em)}
    if score: cand = score(cand)
    best = [0.0] + [INF] * n; prev = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if (i, j) not in cand: break
            w = (atoms[j - 1][1] - atoms[i][0]) / em
            if j - i > 1 and w > max(ww + .2, 1.16 * ww): break
            g = max(((atoms[k + 1][0] - atoms[k][1]) / em for k in range(i, j - 1)), default=0)
            c = (max(0, ww - w)) ** 2 + (2.2 * g) ** 2 * (j - i > 1) + .03
            if j - i > 1 and g > .3 and not score: c += 1
            if score: c = geo * c + cand[i, j]
            if best[i] + c < best[j]: best[j], prev[j] = best[i] + c, i
    r = []; j = n
    while j: r.append((prev[j], j)); j = prev[j]
    return r[::-1]

def _words(at, em, X, vertical):
    """한중일 문서에 섞인 로마자 낱말의 범위. 붙어 찍힌 글자는 하나하나로는 로마자 같지 않으므로 이어진 조각들을 함께 본다."""
    P = M.predict(X, vertical); k = P.argmax(1); out = []; i = 0; n = len(at); gap = [1e9] + [at[t][0] - at[t - 1][1] for t in range(1, n)] + [1e9]
    while i < n:
        if k[i] not in (M.LATIN, M.BAD) or at[i][1] - at[i][0] > 1.5 * em: i += 1; continue
        j = i + 1
        while j < n and k[j] in (M.LATIN, M.BAD) and gap[j] < .13 * em and at[j][1] - at[j][0] < 1.5 * em: j += 1
        m = float(P[i:j, M.LATIN].mean())
        st = [(i, j)] if j - i > 2 and m > .33 or j - i == 2 and m > .6 else []
        while st:                                                # 낱말 사이까지 이어졌으면 가장 벌어진 데에서 가른다
            a, b = st.pop(); g = np.array(gap[a + 1:b]); t = float(g.max()) if len(g) else 0
            if t > max(.07 * em, 2.2 * np.median(g) if len(g) else 0) or len(g) and at[b - 1][1] - at[a][0] > 9 * em: c = a + 1 + int(g.argmax()); st += [(a, c), (c, b)]
            elif b - a > 1: out.append((a, b))
        i = j
    return out

def _split_wide(col, a, b, em):
    """맞닿은 글자를 한 글자 폭 근처의 가장 얇은 곳에서 가른다."""
    if b - a <= 1.3 * em: return [(a, b)]
    n = max(2, int(round((b - a) / (.98 * em)))); st = (b - a) / n; cuts = [a]
    for k in range(1, n):
        c = a + k * st; lo = int(max(cuts[-1] + .4 * em, c - .22 * em)); hi = int(min(b - .4 * em, c + .22 * em))
        if hi <= lo: continue
        seg = col[lo:hi]; m = lo + int(np.argmin(seg + .02 * em * np.abs(np.arange(lo, hi) - c) / em))
        if col[m] <= .22 * em: cuts.append(m)
    return list(zip(cuts, cuts[1:] + [b]))

def _overlaps(base, col, at, em):
    """자간을 좁혀 이웃 글자의 끝이 서로 조금 겹친 데를 찾아 가른다. 세로로 빈 데가 없어도 획의 덩이는 떨어져 있다."""
    if all(b - a <= 1.08 * em for a, b in at): return at
    st = cv2.connectedComponentsWithStats(base.astype(np.uint8), connectivity=8)[2][1:]; st = st[st[:, 4] > 3]; out = []
    for a, b in at:
        q = st[(st[:, 0] < b) & (st[:, 0] + st[:, 2] > a)]
        if b - a <= 1.08 * em or len(q) < 2: out.append((a, b)); continue
        x0, x1 = q[:, 0][:, None], (q[:, 0] + q[:, 2])[:, None]; x = np.arange(a + int(.15 * em), b - int(.15 * em))[None]
        over = np.where(x0 + x1 < 2 * x, x1 - x, x - x0).clip(0).max(0); ok = over <= .1 * em; cuts = [a]
        for i, j in runs(ok):
            z = np.arange(i, j); m = int(x[0, z[np.argmin(over[z] + col[x[0, z]] / em)]])
            if m - cuts[-1] > .1 * em and b - m > .1 * em: cuts.append(m)
        out += list(zip(cuts, cuts[1:] + [b]))
    return out

def _ref(line, base, at):
    """칸을 나누기 전에 쓰는 어림 중심선. 키 큰 획 묶음의 가운데다."""
    v = []
    for a, b in at:
        r = np.flatnonzero(base[:, a:b].any(1))
        if len(r) and .68 * line.em < r[-1] - r[0] < 1.15 * line.em: v.append(((a + b) / 2, (r[0] + r[-1] + 1) / 2))
    if len(v) >= 8:                                            # 살짝 기운 줄
        x, y = np.array(v).T; k = np.ones(len(x), bool)
        for _ in range(3):
            p, q = np.polyfit(x[k], y[k], 1); r = np.abs(y - p * x - q); k = r < max(.06 * line.em, 2 * np.median(r))
            if k.sum() < 6: break
        if abs(p) < .03: return lambda t: p * t + q
    m = float(np.median([t[1] for t in v])) if len(v) > 2 else base.shape[0] / 2
    return lambda x: m

def segment(line: Line, ink, chars, lang, ww=.92, vertical=False):
    """줄을 칸으로 나눈다. chars가 있으면(글꼴 PDF) 글자 상자를 믿고, 없으면 기하만 쓴다."""
    em = line.em
    base = ink[int(line.b0):int(line.b1)]
    col = base.sum(0)
    atoms = [(int(a), int(b)) for a, b in runs(col > 0)]
    if not atoms: return
    cells = []
    if chars:
        cs = sorted(chars, key=lambda c: (c[1] + c[3]) / 2)
        cur = []; space = False
        for c in cs:
            if c[0].isspace() or c[0] in '\u200b\ufeff\xad':
                space = space or c[0].isspace(); continue
            if cur and c[1] < cur[-1][1] + .35 * (cur[-1][3] - cur[-1][1]):       # 겹친 글자(합성, 위첨자)
                cur[-1][3] = max(cur[-1][3], c[3]); cur[-1][0] += c[0]; continue
            cur.append([c[0], c[1], c[2], c[3], c[4], space]); space = False
        line.end_space = space
        bounds = []
        for u, v in zip(cur, cur[1:]):
            m = (u[3] + v[1]) / 2
            lo, hi = int(max(0, min(m, u[3]) - CUT * em)), int(min(len(col), max(m, v[1]) + CUT * em) + 1)
            lo, hi = max(lo, int((u[1] + u[3]) / 2)), min(hi, int((v[1] + v[3]) / 2) + 1)      # 옆 글자의 가운데를 넘지 않는다
            if hi - lo < 1: bounds.append(m); continue
            s = col[lo:hi]; s = s + .25 * np.abs(np.arange(lo, lo + len(s)) - m) * (s > 0); z = np.flatnonzero(s == s.min())
            bounds.append(lo + float(z[np.argmin(np.abs(z + lo - m))]) + .5)
        E = [0] + bounds + [len(col)]
        for k, u in enumerate(cur):
            a, b = int(E[k]), int(max(E[k + 1], E[k] + 1)); nz = np.flatnonzero(col[a:b])
            if not len(nz):
                if cells: cells[-1].cut1 = E[k + 1]
                continue
            c = Cell(a + nz[0], a + nz[-1] + 1, E[k], E[k + 1], text=u[0], space=u[5]); cells.append(c)
        for i, c in enumerate(cells):
            if i == 0: c.brk = False; c.cut0 = 0; continue
            p = cells[i - 1]; c.cut0 = p.cut1
            a, b = p.text[-1:], c.text[:1]
            wordy = (not is_cjk(a) and not is_cjk(b))
            hang = lang == 'ko' and 0xAC00 <= ord(b) <= 0xD7A3 and 0xAC00 <= ord(a) <= 0xD7A3
            c.brk = c.space or not (b in NO_START or a in NO_END or wordy)
            c.soft = hang and not c.space
    else:
        at = [s for a, b in (atoms if lang == 'en' else _overlaps(base, col, atoms, em)) for s in _split_wide(col, a, b, em)]
        rf = _ref(line, base, at)
        def tick(k):                                           # 줄 아래쪽(세로쓰기는 오른쪽)에 놓인 쉼표만 한 조각
            p, q = at[k]; r = np.flatnonzero(base[:, p:q].any(1)); m = rf((p + q) / 2)
            return q - p < .3 * em and r[-1] - r[0] < .45 * em and (r[-1] < m - .02 * em if vertical else r[0] > m + .02 * em)
        tk = [tick(k) for k in range(len(at))]
        def glued(i, j): return j - i > 1 and at[j - 1][1] - at[i][0] > (ww + .08) * em and (tk[i] and at[j - 1][1] - at[i + 1][0] > .7 * em or tk[j - 1] and at[j - 2][1] - at[i][0] > .7 * em)      # 온전한 글자에 쉼표가 붙어 한 글자보다 넓어진 것
        def score(cand):
            K = list(cand); X = [M.feature(base, rf(( at[i][0] + at[j - 1][1]) / 2), em, at[i][0], at[j - 1][1], (at[i][0] - at[i - 1][1]) / em if i else .3, (at[j][0] - at[j - 1][1]) / em if j < len(at) else .3) for i, j in K]
            P = M.predict(X, vertical); return {k: (.12 if vertical else .08) * (j - i) * float(-np.log(max(1e-4, 1 - p[M.BAD]))) + 1.0 * glued(i, j) for k, p in zip(K, P) for i, j in [k]}
        W = [] if lang == 'en' else _words(at, em, [M.feature(base, rf((p + q) / 2), em, p, q, (p - at[k - 1][1]) / em if k else .3, (at[k + 1][0] - q) / em if k + 1 < len(at) else .3) for k, (p, q) in enumerate(at)], vertical)
        inw = {k: n for n, (i, j) in enumerate(W) for k in range(i, j)}; word = []
        for i, j in _groups_dp(at, em, ww, score, .35 if vertical else 1.0):
            for p, q in ([(k, k + 1) for k in range(i, j)] if any(k in inw for k in range(i, j)) else [(i, j)]): cells.append(Cell(at[p][0], at[q - 1][1], 0, 0)); word.append(inw.get(p))
        for i, c in enumerate(cells):
            c.cut0 = 0 if i == 0 else (cells[i - 1].x1 + c.x0) / 2
            if i: cells[i - 1].cut1 = c.cut0
        cells[-1].cut1 = len(col)
    if not cells: return
    cells[-1].cut1 = len(col)
    geo = []
    for i, c in enumerate(cells):
        c.gap = 0 if i == 0 else max(0.0, (c.x0 - cells[i - 1].x1) / em)
        rows = np.flatnonzero(base[:, int(c.x0):int(np.ceil(c.x1))].any(1))
        t, b = (rows[0], rows[-1] + 1) if len(rows) else (0, 0)
        w, h = (c.x1 - c.x0) / em, (b - t) / em
        c.big = h > .68 and .55 < w < 1.2
        geo.append((w, h, t / em, b / em))
    line.cells = cells
    # 중심선
    pts = [((c.x0 + c.x1) / 2, line.b0 + (g[2] + g[3]) / 2 * em) for c, g in zip(cells, geo) if c.big]
    if len(pts) >= 6:
        x, y = np.array(pts).T; k = np.ones(len(x), bool)
        for _ in range(3):
            a, b = np.polyfit(x[k], y[k], 1); r = np.abs(y - a * x - b); k = r < max(.05 * em, 2 * np.median(r))
            if k.sum() < 5: break
        line.ref = (float(a), float(b)) if abs(a) < .03 else (0.0, float(np.median(y)))
        if len(pts) >= 8:                                # 책등 쪽으로 휜 줄. 이웃한 다섯 글자의 가운데값으로 휨을 따라간다
            d = y - line.ref[0] * x - line.ref[1]; loc = np.array([np.median(d[max(0, i - k_):i + k_ + 1]) for i in range(len(d)) for k_ in [max(1, min(2, i, len(d) - 1 - i))]]); loc = np.convolve(np.pad(loc, 1, 'edge'), [.25, .5, .25], 'valid')
            if np.abs(loc).max() > .05 * em and np.abs(d - loc).mean() < .6 * np.abs(d).mean():
                for c in cells: c.bend = float(np.clip(np.interp((c.x0 + c.x1) / 2, x, loc), -.4 * em, .4 * em))
    elif pts: line.ref = (0.0, float(np.median([p[1] for p in pts])))
    else: line.ref = (0.0, (line.b0 + line.b1) / 2)
    if chars:
        line.latin = sum(not is_cjk(c.text[:1] or ' ') for c in cells) > .7 * len(cells)
        for c in cells: c.kind = M.klass(c.text[:1])
        return
    classify(line, base, geo, vertical)
    # 글자를 모르는 채로 줄바꿈 금지 자리를 짚는다
    for i, c in enumerate(cells):
        if i == 0: c.brk = False; continue
        w, h, t, b = geo[i]; pw, ph, _, _ = geo[i - 1]
        after = cells[i + 1].gap if i + 1 < len(cells) else .5
        pb = cells[i - 1].gap if i > 1 else .5
        nostart = (w < .5 and h < .5 and not (b < .62 and c.gap > after + .12)) or (w < .42 and h > .7 and after > c.gap + .15) or (h < .62 and b < .68 and w < .6 and c.gap < .15)
        nostart |= .3 < w < .56 and h > .7 and after > c.gap + .3
        noend = (pw < .5 and ph > .7 and pb > c.gap + .15) or (pw < .5 and ph < .5 and pb > c.gap + .15)
        if w < .6 and pw < .6 and c.gap < .17 and .5 < h < .9 and .5 < ph < .9 and not c.big and not cells[i - 1].big: noend = True   # 숫자 묶음
        if max(w, pw) < .56 and c.gap < .26 and .5 < h < .78 and abs(h - ph) < .06 and abs(b - geo[i - 1][3]) < .06: noend = True        # 1처럼 좁은 숫자는 사이가 벌어져 보인다
        q = cells[i - 1]
        if c.sure: nostart = c.kind in (M.CLOSE, M.STOP, M.DOT, M.SMALL, M.BAR)
        if q.sure and c.sure: noend = q.kind == M.OPEN or (q.kind == c.kind == M.LATIN and c.gap < (.36 if min(w, pw) < .3 else .24)) or (M.LATIN in (q.kind, c.kind) and w < .7 and pw < .7 and c.gap < .17)
        elif q.sure and q.kind == M.OPEN: noend = True
        if not c.sure and c.pn > .5: nostart = True
        if not q.sure and q.po > .45: noend = True
        if lang == 'ko' and c.x0 - q.x1 < 1: noend = True              # 맞붙은 획에서 가른 자리는 글자 경계라고 믿지 않는다
        if c.gap < .05 and min(w, pw) < .72 and M.LATIN in (q.kind, c.kind): noend = True
        nostart |= w < .32 and h < .36 and b > .4 and c.kind != M.LATIN
        if lang in ('zh', 'ja') and not vertical and not nostart: nostart = _stop_first(base, c, line)
        c.brk = not (nostart or noend)
        if word[i] is not None and word[i] == word[i - 1]: c.brk = False
        elif word[i] is not None and word[i - 1] is not None and c.gap > .07 and not nostart and q.kind != M.OPEN: c.brk = True      # 낱말 사이
    if not chars:
        for c, k in zip(cells, word):
            if k is not None and c.kind == M.OTHER: c.kind = M.LATIN; c.sure = True
    if lang != 'en' and not chars: _warichu(line, base)

def _warichu(line, base):
    """할주는 첫째 줄을 다 읽고 둘째 줄을 읽으므로 가운데에서 끊지 않는다. 한 줄 높이에 작은 글자가 두 줄로 들어간 구간을 찾는다."""
    cs, e = line.cells, line.em; two = []
    for c in cs:
        r = base[:, int(c.x0):int(np.ceil(c.x1))].any(1); R = runs(r); H = len(r)
        two.append(1 if len(R) >= 2 and max(b - a for a, b in R) < .6 * e and any(.36 * H < (R[i][1] + R[i + 1][0]) / 2 < .64 * H for i in range(len(R) - 1)) else 0 if max((b - a for a, b in R), default=0) >= .6 * e else .5)     # 한쪽 줄에만 글자가 있으면 .5
    i = 0
    while i < len(cs):
        j = i
        while j < len(cs) and two[j] and (j == i or cs[j].gap < .45): j += 1
        if j - i >= 2 and sum(t == 1 for t in two[i:j]) >= max(2, .6 * (j - i)) and 1.4 * e < cs[j - 1].x1 - cs[i].x0 < 9 * e:
            z = base[:, int(cs[i].x0):int(np.ceil(cs[j - 1].x1))]; mid = z[int(.3 * len(z)):max(int(.3 * len(z)) + 1, int(.7 * len(z)))].mean(1)
            if mid.min() < .02:
                for c in cs[i + 1:j]: c.brk = False
        i = max(j, i + 1)

def _stop_first(base, c, line):
    """마침표·쉼표와 따옴표가 한 칸에 붙어 있어도(。” ,“) 맨 앞 조각이 낮고 작으면 줄 처음에 두지 않는다."""
    f = base[:, int(c.x0):int(np.ceil(c.x1))]; e = line.em; col = f.any(0); z = np.flatnonzero(~col)
    if not len(col) or not len(z): return False
    mid = line.ref[0] * c.x0 + line.ref[1] - line.b0
    for q, p in runs(~col):                                      # ”， 처럼 위에 붙은 따옴표 뒤에 낮은 부호가 온 칸
        if q < .12 * e or len(col) - p < .06 * e: continue
        u, d = np.flatnonzero(f[:, :q].any(1)), np.flatnonzero(f[:, p:].any(1))
        if d[0] < mid + .08 * e or d[-1] - d[0] > .42 * e: continue
        if u[-1] < mid + .02 * e and u[-1] - u[0] < .42 * e or q < .36 * e and u[-1] - u[0] > .7 * e and len(col) - p < .3 * e: return True      # ）， 도 같다
    if not .05 * e < z[0] < .32 * e: return False
    r = np.flatnonzero(f[:, :z[0]].any(1))
    return bool(len(r)) and r[-1] - r[0] < .34 * e and (r[0] + r[-1]) / 2 > line.ref[0] * c.x0 + line.ref[1] - line.b0 + .2 * e

def classify(line, base, geo, vertical):
    """칸의 부류를 매기고 이웃을 보아 다듬는다."""
    cs, em = line.cells, line.em; a, b = line.ref
    X = [M.feature(base, a * (c.x0 + c.x1) / 2 + b - line.b0, em, c.x0, c.x1, c.gap if i else .3, cs[i + 1].gap if i + 1 < len(cs) else .3) for i, c in enumerate(cs)]
    P = M.predict(X, vertical); bad = P[:, M.BAD].copy(); P[:, M.BAD] = 0
    for i, (w, h, _, _) in enumerate(geo): P[i, M.OTHER] += bad[i] * .9 * (w > .6 and h > .55)     # 잘못 묶였다고 본 칸은 남은 확률이 잡음뿐이라, 글자만 하면 보통 글자로 둔다
    P /= P.sum(1, keepdims=True) + 1e-9; K = P.argmax(1)
    for i, c in enumerate(cs):
        w, h, t, bt = geo[i]; mid = (t + bt) / 2 - (a * (c.x0 + c.x1) / 2 + b - line.b0) / em
        L = i > 0 and K[i - 1] == M.LATIN and c.gap < .2; R = i + 1 < len(cs) and K[i + 1] == M.LATIN and cs[i + 1].gap < .2
        if not vertical and w < .3 and .5 < h < .85 and K[i] != M.LATIN and K[i] not in (M.OPEN, M.CLOSE):           # 숫자 1
            if (i > 0 and K[i - 1] == M.LATIN and c.gap < .36) or (i + 1 < len(cs) and K[i + 1] == M.LATIN and cs[i + 1].gap < .36): K[i] = M.LATIN; P[i, M.LATIN] = .9
        if K[i] == M.STOP and max(w, h) > (1.05 if min(w, h) < .5 and P[i, M.STOP] > .8 else .75): K[i] = M.OTHER       # 물음표와 쌍점은 좁고 길다
        if K[i] == M.SMALL and max(w, h) > .82: K[i] = M.OTHER
        if w < .6 and K[i] != M.LATIN and ((L and R) or ((L or R) and P[i, M.LATIN] > .05)): K[i] = M.LATIN; P[i, M.LATIN] = .9
        elif vertical and K[i] == M.STOP and L and mid > 0: K[i] = M.LATIN
        elif K[i] == M.LATIN and not L and not R and ((vertical and w > .3) or (P[i, M.LATIN] < .9 and w > .5)): K[i] = M.OTHER
        if vertical and w < .2 and h > .74 and abs(mid) < .1 and K[i] in (M.LATIN, M.BAR, M.OPEN, M.CLOSE) and not (L and R): K[i] = M.OTHER      # 一
        if vertical and K[i] == M.OTHER and max(w, h) < .42 and mid < -.12: K[i] = M.STOP
        c.kind = int(K[i]); c.sure = bool(P[i, K[i]] > .6); c.pn = float(P[i, [M.CLOSE, M.STOP, M.DOT, M.SMALL, M.BAR]].sum()); c.po = float(P[i, M.OPEN])

def valley(x, lo, hi, bw=.02):
    """붙은 사이와 띄운 사이, 두 무리의 가운데에서 가장 성긴 자리. 두 무리로 갈리지 않으면 None."""
    x = np.sort(x[(x > lo) & (x < hi)]); n = len(x)
    if n < 60: return None
    c = np.cumsum(x); k = np.arange(1, n); j = int(np.argmax(k * (n - k) * (c[:-1] / k - (c[-1] - c[:-1]) / (n - k)) ** 2)) + 1
    a, b = np.median(x[:j]), np.median(x[j:])
    if b - a < .12: return None
    t = np.linspace(a, b, 81); den = sum(np.exp(-.5 * ((t[:, None] - q[None]) / bw) ** 2).sum(1) for q in np.array_split(x, n // 4000 + 1))
    m = den <= den.min() + .35; p = q = int(np.argmin(den))
    while p and m[p - 1]: p -= 1
    while q < 80 and m[q + 1]: q += 1
    return float(t[p] + t[q]) / 2

def pitch(p, c, em):
    """이웃한 두 칸이 떨어진 정도. 한글은 글자 자리의 너비가 고르고 획의 너비가 들쭉날쭉해서 빈틈에 가운데 사이의 거리를 섞어 본다. 온전한 글자끼리가 아니면 None."""
    w = p.x1 - p.x0, c.x1 - c.x0
    return .5 * c.gap + .25 * (c.x0 + c.x1 - p.x0 - p.x1) / em if min(w) > .55 * em and max(w) < 1.15 * em else None

def mark_latin(line: Line, ink, thr, kinds=False):
    """낱말 사이가 뜬 구간 안에서 좁은 획 묶음만 이어지면 로마자로 보고 안 가른다."""
    cs = line.cells; em = line.em
    if not cs: return
    base = ink[int(line.b0):int(line.b1)]; col = base.any(0)
    seg = [0] + [i for i, c in enumerate(cs) if i and c.gap > thr] + [len(cs)]
    lat = 0
    for a, b in zip(seg, seg[1:]):
        x0, x1 = int(cs[a].x0), int(cs[b - 1].x1)
        r = runs(col[x0:x1]); w = np.array([q - p for p, q in r]) / em
        if kinds and sum(c.kind == M.LATIN for c in cs[a:b]) < .5 * (b - a): continue        # 좁은 가나가 이어진 자리를 로마자 낱말로 보지 않는다
        if len(r) >= 3 and (w[w > .68].sum() < .25 * w.sum()) and (x1 - x0) / em < 9:
            for c in cs[a + 1:b]: c.brk = False
            if a: cs[a].space = True
            if b < len(cs): cs[b].space = True
            lat += b - a
    line.latin = lat > .8 * len(cs)
