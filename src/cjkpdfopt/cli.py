from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pymupdf, cv2
from . import __version__, page as P, build, layout, model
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

def convert(path, lang, dev=None, pages=None, raster=False, jobs=1, sink=None, direction='keep', tick=None, **opts):
    dev = dev or Device(); n = len(pymupdf.open(path)); idx = parse_pages(pages, n); A = [(path, i, raster) for i in idx]
    works = []
    def take(it):
        for w in it:
            works.append(w)
            if tick: tick(len(works), len(A))
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex: take(ex.map(_one, A))
    else: take(map(_one, A))
    info = build.analyze(works, lang, jobs); out, st = build.compose(works, info, dev, lang, sink, direction, **opts)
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
    a = argparse.ArgumentParser(prog='cjkpdfopt', description=m('PDF의 본문을 전자책 단말기, 휴대전화, 태블릿의 화면 크기에 맞춰 다시 배열한다', 'Rearrange the body text of a PDF to fit the screen of an e-reader, phone or tablet'))
    a.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    a.add_argument('input', help=m('원본 PDF', 'source PDF'))
    a.add_argument('-o', '--output', help=m('결과 PDF(기본: 원본이름.reflow.pdf)', 'output PDF (default: <input>.reflow.pdf)'))
    a.add_argument('-l', '--lang', choices=['ko', 'ja', 'zh', 'en'], required=True, help=m('문서의 언어(한국어 ko, 일본어 ja, 중국어 zh, 영어 en)', 'language of the document: Korean ko, Japanese ja, Chinese zh, English en'))
    a.add_argument('--pages', help=m('쪽 범위. 예: 10-40,55', 'page ranges, e.g. 10-40,55'))
    a.add_argument('--screen', default='1072x1448', help=m('단말기 화면의 픽셀 수(기본 %(default)s)', 'screen size in pixels (default %(default)s)'))
    a.add_argument('--ppi', type=int, default=300, help=m('단말기 화면의 ppi(기본 %(default)s)', 'screen density (default %(default)s)'))
    a.add_argument('--font-pt', type=float, default=10.5, help=m('본문 글자 크기(기본 %(default)s)', 'body text size (default %(default)s)'))
    a.add_argument('--leading', type=float, default=1.62, help=m('줄 간격(기본 %(default)s)', 'line spacing (default %(default)s)'))
    a.add_argument('--margin-mm', type=float, default=3.2, help=m('여백 mm(기본 %(default)s)', 'margin in mm (default %(default)s)'))
    a.add_argument('--direction', choices=['keep', 'horizontal'], default='keep', help=m('세로쓰기 문서를 그대로 둘지(keep) 가로쓰기로 바꿀지(horizontal)', 'keep vertical text vertical (keep) or turn it horizontal (horizontal)'))
    a.add_argument('--footnotes', choices=build.NOTES, default='after', help=m('각주 위치: 문단 뒤(after), 화면 아래(bottom), 문서 끝(end), 빼기(remove). 기본 after', 'footnotes: after the paragraph, at the bottom of the screen, at the end of the document, or removed (default after)'))
    a.add_argument('--page-numbers', choices=build.KEEP, default='remove', help=m('원본의 쪽 번호: 빼기(remove), 화면마다 표시(keep). 기본 remove', 'original page numbers: remove them, or keep them on every screen (default remove)'))
    a.add_argument('--running-heads', choices=build.KEEP, default='remove', help=m('쪽 위아래의 책 이름이나 장 이름: 빼기(remove), 화면마다 표시(keep). 기본 remove', 'running heads and feet: remove them, or keep them on every screen (default remove)'))
    a.add_argument('--device', choices=layout.DEVICES, help=m('문서 분석 모델을 돌릴 장치: GPU가 있으면 GPU(auto), GPU만(gpu), CPU만(cpu). 기본 auto', 'where to run the layout model: the GPU if there is one (auto), only the GPU, or only the CPU (default auto)'))
    a.add_argument('--jobs', type=int, default=3, help=m('동시에 처리할 쪽 수(기본 %(default)s)', 'number of pages processed at once (default %(default)s)'))
    x = a.parse_args(argv); w, h = map(int, x.screen.lower().split('x'))
    if not os.path.isfile(x.input): a.error(m('파일이 없습니다: ', 'no such file: ') + x.input)
    o = x.output or x.input.rsplit('.', 1)[0] + '.reflow.pdf'
    if os.path.exists(o) and os.path.samefile(o, x.input): a.error(m('결과 파일이 원본과 같습니다. 다른 이름을 적어 주세요', 'the output file is the same as the input; choose another name'))
    if x.device: os.environ['CJKPDFOPT_DEVICE'] = x.device                       # 작업자 프로세스도 이 값을 본다
    if x.device == 'gpu' and not layout.has_gpu(): a.exit(1, m('쓸 수 있는 GPU를 찾지 못했습니다. --device cpu로 실행하세요', 'no usable GPU was found; run with --device cpu') + '\n')
    say = lambda s: print(s, file=sys.stderr, flush=True)
    try: model.path(lambda n, z: say(m('문서 분석 모델 내려받는 중', 'downloading the layout model') + f' {n >> 20}/{z >> 20}MB'))      # 작업자를 띄우기 전에 한 번만 받는다
    except Exception as e: a.exit(1, m('문서 분석 모델을 내려받지 못했습니다', 'could not fetch the layout model') + f': {e}\n{model.URL}\nCJKPDFOPT_MODEL\n')
    dev = Device(w, h, x.ppi, x.font_pt, x.leading, x.margin_mm); t = time.time(); out = Writer(o, dev)
    def tick(k, n):
        if k == n or k % 10 == 0: say(m(f'{k}/{n}쪽 분석함, {time.time() - t:.0f}초', f'analyzed {k}/{n} pages, {time.time() - t:.0f}s'))
    works, info, _, st = convert(x.input, x.lang, dev, x.pages, jobs=x.jobs, sink=out, direction=x.direction, tick=tick, footnotes=x.footnotes, page_numbers=x.page_numbers, running_heads=x.running_heads)
    out.close(); s = time.time() - t
    print(m(f'원본 {len(works)}쪽을 {out.n}쪽으로 바꿨습니다({s:.0f}초). {o}', f'pages: {len(works)} -> {out.n} ({s:.0f}s), {o}'))
    print(m('빠진 글자 검사: 이상 없음' if not st['px_lost'] else f"빠진 글자 검사: 글자 부분 {st['px_text']:,}픽셀 가운데 {st['px_lost']:,}픽셀이 빠졌습니다", 'missing character check: none missing' if not st['px_lost'] else f"missing character check: {st['px_lost']:,} of {st['px_text']:,} character pixels are missing"))
