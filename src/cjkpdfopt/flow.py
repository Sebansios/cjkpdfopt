"""조판: 칸을 화면 폭에 맞춰 다시 놓고 쪽을 만든다."""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2, numpy as np

@dataclass
class Device:
    w: int = 1072; h: int = 1448; ppi: int = 300
    font_pt: float = 10.5; leading: float = 1.62; margin_mm: float = 3.2
    @property
    def em(self): return self.font_pt / 72 * self.ppi
    @property
    def margin(self): return int(self.margin_mm / 25.4 * self.ppi)

@dataclass
class Glyph:
    img: np.ndarray               # 글틀 방향 회색 조각
    adv: float                    # 잉크 폭(px)
    off: float                    # 조각 왼쪽 끝에서 잉크까지
    up: float                     # 중심선에서 조각 위 끝까지
    down: float
    gap: float                    # 앞 칸과의 간격(px)
    space: bool; brk: bool; soft: bool
    src: tuple = ()               # (쪽, 글틀 상자, 세로 여부)
    text: str = ''
    hide: bool = False            # 줄 안에 남으면 지우는 줄 끝 붙임표
    rail: bool = False            # 원본에서 앞 칸과 옆줄이 이어져 있는가

@dataclass
class Para:
    glyphs: list; em: float; align: str = 'justify'
    first: float = 0.0; left: float = 0.0; before: float = 0.0; role: str = 'body'; even: bool = False

@dataclass
class Pic:
    img: np.ndarray; scale: float; role: str = 'atomic'; src: tuple = (); turn: bool = True; before: float = 0.0

@dataclass
class Out:
    img: np.ndarray; vertical: bool; placed: list = field(default_factory=list)

def break_lines(p: Para, width):
    """줄바꿈. 앞에서부터 채우되 금칙과 낱말을 지키고, 벌어짐이 심하면 낱말 안에서도 끊는다."""
    g = p.glyphs; n = len(g); lines = []; i = 0
    while i < n:
        avail = width - p.left - (p.first if i == 0 else 0)
        x = 0.0; j = i; last = -1; lastsoft = -1
        slack_ok = .02 * p.em
        while j < n:
            add = g[j].adv + (g[j].gap if j > i else 0)
            if j > i and g[j - 1].hide: add -= g[j - 1].adv
            if j > i:
                if g[j].brk and not g[j].soft: last = j; xl = x
                if g[j].brk: lastsoft = j; xs = x
            if j > i and x + add > avail + slack_ok * max(1, j - i) * .5: break
            x += add; j += 1
        if j >= n: lines.append((i, n, x, True)); break
        k = last
        if lastsoft > last:
            nsp = sum(1 for q in range(i + 1, last) if g[q].space) if last > 0 else 0
            if last < 0 or (avail - xl) / max(1, nsp) > .55 * p.em: k = lastsoft
        if k <= i: k = max(j, i + 1)
        w = sum((0 if g[q].hide and q < k - 1 else g[q].adv) + (g[q].gap if q > i else 0) for q in range(i, k))
        lines.append((i, k, w, False)); i = k
    return lines

def place_line(p, i, k, w, last, width, canvas_h=None):
    """줄 안의 x 자리. 남는 폭은 낱말 사이에 먼저, 없으면 글자 사이에 고르게 준다."""
    g = p.glyphs; left = p.left + (p.first if i == 0 else 0); avail = width - left
    extra = avail - w; xs = []; addsp = addall = 0.0
    if p.align == 'center': left += extra / 2
    elif p.align == 'right': left += extra
    elif not last or extra < 0:
        sp = [q for q in range(i + 1, k) if g[q].space]; ga = [q for q in range(i + 1, k) if g[q].brk]
        if extra < 0: addall = extra / max(1, k - i - 1)
        elif p.even and ga:                                   # 중국어와 일본어는 로마자 낱말의 앞뒤를 조금 벌리고, 나머지는 글자 사이에 고르게 나눈다
            addsp = min(.2 * p.em, extra / len(sp)) if sp else 0.0; per = (extra - addsp * len(sp)) / len(ga)
            addall = None if per <= .3 * p.em else 0.0
            if addall is not None and sp: addsp = min(.9 * p.em, extra / len(sp))
        elif sp and extra / len(sp) <= .6 * p.em: addsp = extra / len(sp)
        elif ga and extra / len(ga) <= .2 * p.em: addall = None; per = extra / len(ga)
        elif sp: addsp = min(.9 * p.em, extra / len(sp))
    x = left
    for q in range(i, k):
        if q > i:
            x += g[q].gap + (addsp if g[q].space else 0)
            if addall is None: x += per if g[q].brk else 0
            else: x += addall
        xs.append(x); x += 0 if g[q].hide and q < k - 1 else g[q].adv
    return xs

class Composer:
    """한 방향 글틀에서 쪽을 채운다. 세로쓰기면 다 채운 뒤 시계 방향으로 돌린다."""
    def __init__(self, dev: Device, sink=None, inset=(0, 0, 0, 0), edge=None):
        self.dev = dev; self.pages: list[Out] = []; self.sink = sink or self.pages.append; self.v = None; self.cur = None
        self.inset = inset; self.edge = edge                    # 위, 오른쪽, 아래, 왼쪽에 비워 둘 폭과 그 자리에 그리는 함수
        self.queue = []; self.feet = []                         # 화면 아래에 놓을 각주 줄. 차례를 기다리는 것과 이 화면에 놓을 것
    def _open(self):
        d = self.dev; t, r, b, l = self.inset; w, h = d.w - l - r, d.h - t - b; W, H = (h, w) if self.v else (w, h)
        self.cur = np.full((H, W), 255, np.uint8); self.placed = []; self.y = d.margin; self.W, self.H = W, H; self.fresh = True
        self.bot = H - d.margin; self.feet = []; self._foot()
    def flush(self):
        if self.cur is None: return
        if self.feet:
            m = self.dev.margin; y = self.bot + .3 * self.dev.em; self.cur[int(y):int(y) + 2, m:m + int(5 * self.dev.em)] = 120; y += .3 * self.dev.em
            for gs, xs, u, d in self.feet:
                for g, x in zip(gs, xs): self._paste(g.img, m + x - g.off, y + u - g.up); self.placed.append((g, m + x, y + u, 0))
                y += u + d
        if not self.fresh or self.feet:
            im = np.rot90(self.cur, -1).copy() if self.v else self.cur
            if any(self.inset) or self.edge:
                t, r, b, l = self.inset; full = np.full((self.dev.h, self.dev.w), 255, np.uint8); full[t:t + im.shape[0], l:l + im.shape[1]] = im; im = full
                s = next((o[0].src[0] for o in self.placed if o[0].src), None)
                if self.edge and s is not None: self.edge(im, s)
            self.sink(Out(im, self.v, self.placed))
        self.cur = None
    def orient(self, v):
        if self.v != v or self.cur is None:
            if self.v != v: self.drain()
            self.flush(); self.v = v; self._open()
    def newpage(self): self.flush(); self._open()
    def drain(self):
        """기다리는 각주를 모두 내보낸다."""
        while self.queue: self.newpage()
    def note(self, p: Para):
        """각주를 화면 아래에 놓는다. 자리가 모자라면 남은 줄을 다음 화면 아래로 넘긴다."""
        if not p.glyphs: return
        width = self.W - 2 * self.dev.margin; pitch = p.em * min(self.dev.leading, 1.45)
        for i, k, w, last in break_lines(p, width):
            gs = p.glyphs[i:k]; xs = place_line(p, i, k, w, last, width); q = [n for n, g in enumerate(gs) if not g.hide or n == len(gs) - 1]
            u = max(max(g.up for g in gs) + .06 * p.em, pitch / 2); d = max(max(g.down for g in gs) + .06 * p.em, pitch / 2)
            self.queue.append(([gs[n] for n in q], [xs[n] for n in q], u, d))
        self._foot()
    def _foot(self):
        while self.queue:
            h = self.queue[0][2] + self.queue[0][3] + (0 if self.feet else .6 * self.dev.em)
            least = self.dev.margin + .4 * (self.H - 2 * self.dev.margin)       # 본문 자리를 적어도 4할은 남긴다
            if self.bot - h < max(self.y, least): break
            self.bot -= h; self.feet.append(self.queue.pop(0))
    def para(self, p: Para):
        if not p.glyphs: return
        m = self.dev.margin; width = self.W - 2 * m; L = break_lines(p, width); pitch = p.em * self.dev.leading
        if p.before and not self.fresh: self.y += p.before
        if p.role == 'title':
            need = pitch * len(L) + self.dev.em * self.dev.leading * 3
            if self.y + need > self.bot and not self.fresh: self.newpage()
        for n, (i, k, w, last) in enumerate(L):
            gs = p.glyphs[i:k]
            up = max(g.up for g in gs); down = max(g.down for g in gs)
            u = max(up + .06 * p.em, pitch / 2); d = max(down + .06 * p.em, pitch / 2)
            top_u = max(up, .5 * p.em) if self.fresh else u
            if self.y + top_u + max(down, .5 * p.em) > self.bot + 1 and not self.fresh: self.newpage(); top_u = max(up, .5 * p.em)
            cy = self.y + top_u
            pre = None
            for g, x in zip(gs, place_line(p, i, k, w, last, width)):
                if g.hide and g is not gs[-1]: continue
                if g.rail and pre: self._rail(pre[0], m + pre[1], g, m + x, cy, p.em)
                pre = (g, x)
                self._paste(g.img, m + x - g.off, cy - g.up); self.placed.append((g, m + x, cy, n))
            self.y = cy + d; self.fresh = False
    def _rail(self, a, xa, b, xb, cy, em):
        """글자 사이가 벌어져 끊긴 옆줄을 잇는다."""
        x0, x1 = int(round(xa - a.off)) + a.img.shape[1], int(round(xb - b.off))
        if not 0 < x1 - x0 < em: return
        def ends(g, left):
            z = (g.img[:, :3] if left else g.img[:, -3:]).min(1) < 150; k = max(2, int(.25 * em)); body = g.img[:, :k] if left else g.img[:, -k:]; e = np.flatnonzero(np.diff(np.r_[0, z.astype(np.int8), 0])); out = []
            for p, q in zip(e[::2], e[1::2]):
                mid = (p + q) / 2 - g.up
                if q - p < .16 * em and abs(mid) > .42 * em and (body[max(0, p - 1):q + 1].min(0) < 170).mean() > .85: out.append((p - g.up, q - g.up, int(body[p:q].min())))
            return out
        for p, q, u in ends(a, False):
            for s, t, v in ends(b, True):
                if s < q + 2 and p < t + 2:
                    y0, y1 = int(round(cy + (p + s) / 2)), int(round(cy + (q + t) / 2)); y1 = max(y1, y0 + 1)
                    if 0 <= y0 < y1 <= self.H: z = self.cur[y0:y1, max(0, x0 - 1):x1 + 1]; np.minimum(z, np.uint8(max(u, v)), out=z)
    def _paste(self, im, x, y):
        x, y = int(round(x)), int(round(y)); h, w = im.shape
        a, b = max(0, y), min(self.H, y + h); c, d = max(0, x), min(self.W, x + w)
        if b <= a or d <= c: return
        s = self.cur[a:b, c:d]; np.minimum(s, im[a - y:b - y, c - x:d - x], out=s)
    def pic(self, p: Pic):
        m = self.dev.margin; img = np.rot90(p.img, 1) if self.v else p.img
        W, H = self.W - 2 * m, self.H - 2 * m; h, w = img.shape
        s = min(p.scale, W / w, H / h); turn = False
        s2 = min(p.scale, W / h, H / w)
        if p.turn and s < .62 * p.scale and s2 > 1.25 * s: img = np.rot90(img, 1); h, w = img.shape; s = s2; turn = True
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        im = cv2.resize(img.copy(), (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        pad = .45 * self.dev.em; lead = max(pad, p.before)
        if self.y + nh + (0 if self.fresh else pad) > self.bot + 1 and not self.fresh: self.newpage()
        if self.y + nh > self.bot + 1:                                          # 각주가 자리를 차지해 그림이 안 들어가면 각주를 다음으로 미룬다
            self.queue = self.feet + self.queue; self.feet = []; self.bot = self.H - m
        if not self.fresh: self.y += min(lead, max(pad, self.bot - self.y - nh))
        self._paste(im, m + (W - nw) / 2, self.y); self.placed.append((p, m + (W - nw) / 2, self.y, s, turn))
        self.y += nh + pad; self.fresh = False
    def rule(self):
        if self.fresh: return
        m = self.dev.margin; self.y += .35 * self.dev.em
        if self.y > self.bot - 2 * self.dev.em: self.newpage(); return
        self.cur[int(self.y):int(self.y) + 2, m:m + int(5 * self.dev.em)] = 120; self.y += .35 * self.dev.em
