"""글꼴로 만든 작은 문서와 손으로 만든 잉크로 도는 빠른 시험."""
import sys
from pathlib import Path
import numpy as np, pymupdf, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cjkpdfopt import cli, page as P, text as T, flow as F, build

GOTHIC = '/System/Library/Fonts/AppleSDGothicNeo.ttc'          # 내장 korea 글꼴은 빈칸이 한 칸 폭이라 표처럼 보인다
KO = '한국어 문장은 줄이 바뀌어도 낱말의 모양과 띄어쓰기가 남아 있어야 읽을 수 있다. '
JA = '日本語の文章は、句読点が行の頭に来ないように組む。括弧「」も同じである。'

def pdf(tmp_path, text, font, n=9, raster=False, size=11):
    d = pymupdf.open(); p = d.new_page(width=420, height=595)
    kw = {}
    if font == 'korea':
        if not Path(GOTHIC).exists(): pytest.skip('한국어 글꼴 없음')
        font, kw = 'F0', dict(fontfile=GOTHIC)
    assert p.insert_textbox((50, 50, 370, 560), text * n, fontname=font, fontsize=size, lineheight=1.6, **kw) >= 0
    f = tmp_path / 'a.pdf'
    if raster:
        x = p.get_pixmap(dpi=300); e = pymupdf.open(); q = e.new_page(width=420, height=595); q.insert_image(q.rect, pixmap=x); d = e
    d.save(f); return str(f)

@pytest.mark.parametrize('text,font,lang', [(KO, 'korea', 'ko'), (JA, 'japan', 'ja')])
@pytest.mark.parametrize('raster', [False, True])
def test_no_ink_lost_and_kinsoku(tmp_path, text, font, lang, raster):
    works, info, out, st = cli.convert(pdf(tmp_path, text, font, raster=raster), lang)
    assert out and st['px_text'] > 0 and st['px_lost'] == 0
    assert not info['vertical']
    for o in out: assert o.img.min() < 80 and (o.img == 255).mean() > .5

def test_no_line_starts_with_period(tmp_path, monkeypatch):
    seen = []; B = F.break_lines
    monkeypatch.setattr(F, 'break_lines', lambda p, w: [seen.append(p.glyphs[i].text) or (i, k, x, l) for i, k, x, l in B(p, w)])
    cli.convert(pdf(tmp_path, JA, 'japan'), 'ja')
    assert len(seen) > 8 and not [s for s in seen if s and s[0] in T.NO_START]

def test_broken_codes_are_not_trusted():
    bad = [(chr(o), 0, 0, 1, 1, None) for o in list(range(0x0C00, 0x0C20)) + list(range(0x0600, 0x0620)) + list(range(0x0B00, 0x0B20)) + list(range(0x0700, 0x0720))]
    assert P._garbled(bad)
    assert not P._garbled([(c, 0, 0, 1, 1, None) for c in KO + JA])
    assert not P._garbled([(c, 0, 0, 1, 1, None) for c in 'العربية نص طويل بما يكفي لهذا الاختبار الصغير هنا'])

def test_shifted_vertical_boxes_are_settled():
    ink = np.zeros((900, 400), bool); ch = []; L = []
    for c in range(8):
        for r in range(20): ink[40 + r * 40 + 4:40 + r * 40 + 36, 20 + c * 45 + 3:20 + c * 45 + 35] = True; ch.append(('字', 20 + c * 45, 80 + r * 40, 60 + c * 45, 120 + r * 40, None))
        L.append((c * 20, c * 20 + 20))
    out = P._settle(ch, {'f': L}, ink)
    assert out[0][2] == 40 and out[-1][2] == 40 + 19 * 40
    assert P._settle(out, {'f': L}, ink) == out                    # 맞는 상자는 건드리지 않는다

def test_faint_full_stop_survives():
    g = np.full((800, 800), 255, np.uint8)
    for y in range(60, 740, 60):
        for x in range(60, 700, 44): g[y:y + 34, x:x + 5] = 20; g[y:y + 5, x:x + 34] = 20; g[y + 29:y + 34, x:x + 34] = 20
    g[90:100, 706:716] = 190; g[93:97, 709:713] = 255
    assert P.binarize(g)[88:102, 704:718].sum() > 30

def test_low_latin_line_stays_a_line():
    ink = np.zeros((220, 330), bool)
    for y, h in ((10, 40), (173, 40)):
        for x in range(20, 200, 44): ink[y:y + h, x:x + 38] = True
    ink[95:117, 26:130] = True                                    # 소문자뿐인 줄
    L, em = T.find_lines(ink)
    assert len(L) == 3

def test_far_dust_does_not_widen_the_last_cell(tmp_path):
    d = pymupdf.open(pdf(tmp_path, JA, 'japan', n=5)); x = d[0].get_pixmap(dpi=300)
    im = np.frombuffer(x.samples, np.uint8).reshape(x.h, x.w, x.n).copy(); g = im[:, :, 0]
    rows = np.flatnonzero((g < 128).any(1)); y = int(rows[-1]) - 18; right = int(np.flatnonzero((g < 128).any(0))[-1])
    im[y:y + 3, right - 60:right - 57] = 0
    e = pymupdf.open(); q = e.new_page(width=420, height=595); q.insert_image(q.rect, pixmap=pymupdf.Pixmap(pymupdf.csRGB, x.w, x.h, im.tobytes(), False)); f = tmp_path / 'b.pdf'; e.save(f)
    works, info, out, st = cli.convert(str(f), 'ja')
    assert st['px_lost'] == 0
    for b in works[0].blocks:
        for l in b.lines: assert l.cells[-1].cut1 - l.cells[-1].x1 < b.em

def test_short_centred_line_is_not_joined_to_the_next_paragraph(tmp_path):
    d = pymupdf.open(); p = d.new_page(width=420, height=595)
    p.insert_text((170, 70), '猫の話について', fontname='japan', fontsize=17); p.insert_text((188, 94), '山田太郎', fontname='japan', fontsize=11)
    assert p.insert_textbox((50, 104, 370, 560), JA * 9, fontname='japan', fontsize=11, lineheight=1.6) >= 0
    f = tmp_path / 'c.pdf'; d.save(f)
    works, info, out, st = cli.convert(str(f), 'ja')
    seen = [g.text for o in out for g, *_ in o.placed]; t = ''.join(seen); assert '山田太郎' in t
    y = {g.text: c for g, x, c, n in out[0].placed if g.text in '郎'}; first = [c for g, x, c, n in out[0].placed if g.text == '日'][0]
    assert first - y['郎'] > 20

def test_model_path_prefers_the_environment(tmp_path, monkeypatch):
    from cjkpdfopt import model
    f = tmp_path / 'm.onnx'; f.write_bytes(b'x'); monkeypatch.setenv('CJKPDFOPT_MODEL', str(f)); assert model.path() == f
    monkeypatch.setenv('CJKPDFOPT_MODEL', str(tmp_path / 'none'))
    with pytest.raises(FileNotFoundError): model.path()
