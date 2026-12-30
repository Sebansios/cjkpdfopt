from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pymupdf, cv2
from . import __version__, page as P, build, model
from .flow import Device

def _one(a):
    path, i, raster = a
    d = pymupdf.open(path); p = P.load(d, i)
    gt = p.chars
    if raster: p.chars = []
    w = build.claim(p); w.gt = gt if raster else None
    return w

def parse_pages(s, n):
    if not s: return list(range(n))
    r = []
    for t in s.split(','):
        a, _, b = t.partition('-'); r += range(int(a) - 1, min(n, int(b or a)))
    return [i for i in r if 0 <= i < n]

def convert(path, lang, dev=None, pages=None, raster=False, jobs=1, sink=None, direction='keep', tick=None):
    dev = dev or Device(); n = len(pymupdf.open(path)); idx = parse_pages(pages, n); A = [(path, i, raster) for i in idx]
    works = []
    def take(it):
        for w in it:
            works.append(w)
            if tick: tick(len(works), len(A))
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex: take(ex.map(_one, A))
    else: take(map(_one, A))
    info = build.analyze(works, lang); out, st = build.compose(works, info, dev, lang, sink, direction)
    return works, info, out, st

class Writer:
    """화면을 만드는 대로 PDF에 적는다."""
    def __init__(self, path, dev): self.d = pymupdf.open(); self.path, self.dev, self.n = path, dev, 0
    def __call__(self, o):
        q = np.minimum(255, (o.img.astype(np.uint16) + 8) // 17 * 17).astype(np.uint8)       # 전자잉크 16단계
        ok, buf = cv2.imencode('.png', q, [cv2.IMWRITE_PNG_COMPRESSION, 1]); d = self.dev
        pg = self.d.new_page(width=d.w * 72 / d.ppi, height=d.h * 72 / d.ppi); pg.insert_image(pg.rect, stream=buf.tobytes()); self.n += 1
    def close(self): self.d.save(self.path, deflate=True, garbage=3)

def save(out, path, dev):
    w = Writer(path, dev)
    for o in out: w(o)
    w.close()

def _ko():
    import locale
    v = os.environ.get('LC_ALL') or os.environ.get('LC_MESSAGES') or os.environ.get('LANG') or (locale.getlocale()[0] or '')
    return v.lower().startswith('ko')

def main(argv=None):
    ko = _ko(); m = lambda k, e: k if ko else e
    a = argparse.ArgumentParser(prog='cjkpdfopt', description=m('CJK PDF를 전자책 화면에 맞게 다시 조판한다', 'Reflow CJK PDFs for e-reader screens without OCR'))
    a.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    a.add_argument('input', help=m('원본 PDF', 'source PDF'))
    a.add_argument('-o', '--output', help=m('결과 PDF(기본: 원본이름.reflow.pdf)', 'output PDF (default: <input>.reflow.pdf)'))
    a.add_argument('-l', '--lang', choices=['ko', 'ja', 'zh', 'en'], required=True, help=m('문서의 주된 언어', 'main language of the document'))
    a.add_argument('--pages', help=m('쪽 범위. 예: 10-40,55', 'page ranges, e.g. 10-40,55'))
    a.add_argument('--screen', default='1072x1448', help=m('화면 화소 수(기본 %(default)s)', 'screen size in pixels (default %(default)s)'))
    a.add_argument('--ppi', type=int, default=300, help=m('화면 해상도(기본 %(default)s)', 'screen density (default %(default)s)'))
    a.add_argument('--font-pt', type=float, default=10.5, help=m('본문 글자 크기(기본 %(default)s)', 'body text size (default %(default)s)'))
    a.add_argument('--leading', type=float, default=1.62, help=m('행간 배수(기본 %(default)s)', 'line height multiple (default %(default)s)'))
    a.add_argument('--margin-mm', type=float, default=3.2, help=m('여백(기본 %(default)s)', 'margin (default %(default)s)'))
    a.add_argument('--direction', choices=['keep', 'horizontal'], default='keep', help=m('세로쓰기 문서: keep은 세로 그대로, horizontal은 가로쓰기로', 'vertical documents: keep them vertical, or turn them horizontal'))
    a.add_argument('--jobs', type=int, default=3, help=m('동시에 읽을 쪽 수(기본 %(default)s)', 'pages read in parallel (default %(default)s)'))
    x = a.parse_args(argv); w, h = map(int, x.screen.lower().split('x'))
    if not os.path.isfile(x.input): a.error(m('파일이 없습니다: ', 'no such file: ') + x.input)
    o = x.output or x.input.rsplit('.', 1)[0] + '.reflow.pdf'
    if os.path.exists(o) and os.path.samefile(o, x.input): a.error(m('결과가 원본을 덮어씁니다', 'the output would overwrite the input'))
    say = lambda s: print(s, file=sys.stderr, flush=True)
    try: model.path(lambda n, z: say(m('영역 모형 내려받는 중', 'downloading the layout model') + f' {n >> 20}/{z >> 20}MB'))      # 작업자를 띄우기 전에 한 번만 받는다
    except Exception as e: a.exit(1, m('영역 모형을 받지 못했습니다', 'could not fetch the layout model') + f': {e}\n{model.URL}\nCJKPDFOPT_MODEL\n')
    dev = Device(w, h, x.ppi, x.font_pt, x.leading, x.margin_mm); t = time.time(); out = Writer(o, dev)
    def tick(k, n):
        if k == n or k % 10 == 0: say(m(f'{k}/{n}쪽 읽음, {time.time() - t:.0f}초', f'read {k}/{n} pages, {time.time() - t:.0f}s'))
    works, info, _, st = convert(x.input, x.lang, dev, x.pages, jobs=x.jobs, sink=out, direction=x.direction, tick=tick)
    out.close(); s = time.time() - t
    print(m(f'{len(works)}쪽 → {out.n}화면, {s:.1f}초, {o}', f'{len(works)} pages -> {out.n} screens, {s:.1f}s, {o}'))
    print(m(f"잉크 검산: 글 {st['px_text']:,}화소 가운데 잃은 것 {st['px_lost']:,}화소", f"ink check: {st['px_lost']:,} of {st['px_text']:,} text pixels lost"))
