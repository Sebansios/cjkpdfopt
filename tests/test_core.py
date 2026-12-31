"""글꼴로 만든 작은 문서와 손으로 만든 잉크로 도는 빠른 시험."""
import os, sys
from pathlib import Path
import numpy as np, pymupdf, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cjkpdfopt import cli, page as P, text as T, flow as F, build, layout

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

def _rows(o): return sorted({round(c) for g, x, c, n in o.placed})

def _doc(tmp_path, head=True):
    """제목, 빈 줄, 본문, 각주, 장 이름, 쪽 번호가 있는 두 쪽"""
    d = pymupdf.open()
    for k in (0, 1):
        p = d.new_page(width=420, height=595)
        if head: p.insert_text((50, 40), '猫の歴史', fontname='japan', fontsize=9); p.insert_text((360, 40), str(24 + k), fontname='japan', fontsize=9)
        for n, para in enumerate((JA[:-1] * 3, JA[:-1] * 2)):
            y = 90 if n == 0 else 250
            for i in range(0, len(para), 28): p.insert_text((50 if i else 61, y + i // 28 * 18), para[i:i + 28], fontname='japan', fontsize=11)
        p.draw_line((50, 500), (150, 500))
        for i in range(3): p.insert_text((50, 515 + i * 13), ('(1) ' if i == 0 else '    ') + '脚注の文章は本文より小さい字で組むので区別ができる。' , fontname='japan', fontsize=8)
    f = tmp_path / 'd.pdf'; d.save(f); return str(f)

def test_source_gap_between_paragraphs_is_kept(tmp_path):
    works, info, out, st = cli.convert(_doc(tmp_path, head=False), 'ja', pages='1')
    r = np.diff(_rows(out[0])); assert max(r) > 1.6 * np.median(r)             # 원본에서 벌어진 두 문단은 결과에서도 벌어진다

def test_footnotes_page_numbers_and_running_heads(tmp_path):
    f = _doc(tmp_path); R = {}
    for k in build.NOTES: R[k] = cli.convert(f, 'ja', footnotes=k)
    roles = [b.role for w in cli.convert(f, 'ja')[0] for b in w.blocks]
    if 'note' not in roles or 'drop' not in roles: pytest.skip('영역 모형이 각주나 장 이름을 가려내지 못함')
    n = {k: sum(len(o.placed) for o in v[2]) for k, v in R.items()}
    assert n['after'] == n['bottom'] == n['end'] > n['remove']                     # 옮겨도 글자는 그대로이고, 빼면 줄어든다
    assert all(v[3]['px_lost'] == 0 for v in R.values())
    a = cli.convert(f, 'ja')[2]; b = cli.convert(f, 'ja', page_numbers='keep', running_heads='keep')[2]; h = int(1.2 * 43)
    assert a[0].img.shape == b[0].img.shape and all((o.img[:h] < 128).any() for o in b)
    left, right = b[0].img[:h, :536], b[0].img[:h, 536:]; only = cli.convert(f, 'ja', page_numbers='keep')[2][0].img[:h]
    assert (left < 128).any() and (right < 128).any() and not (only[:, :536] < 128).any() and (only[:, 536:] < 128).any()

def test_unknown_option_is_refused(tmp_path):
    with pytest.raises(ValueError): cli.convert(_doc(tmp_path), 'ja', pages='1', footnotes='somewhere')


def test_scan_smudges_are_not_kept_as_running_heads():
    rng = np.random.default_rng(1); smudge = np.full((46, 97), 255, np.uint8)
    for _ in range(25): y, x = rng.integers(2, 42), rng.integers(2, 92); smudge[y:y + 2, x:x + 2] = 0
    number = np.full((46, 97), 255, np.uint8); number[8:38, 20:26] = 0; number[8:38, 45:51] = 0
    assert build._smudge(smudge, 40) and not build._smudge(number, 40)


def test_layout_model_falls_back_to_cpu(monkeypatch):
    class S:
        def __init__(s, v, bad=False): s.v, s.bad = v, bad
        def run(s, _, x):
            if s.bad: raise RuntimeError('device lost')
            return s.v
    x = {'scale_factor': np.array([[1.0, 1.0]])}; one = [np.array([[0, .9, 10, 10, 50, 50.0]])]; far = [np.array([[0, .9, 10, 10, 90, 50.0]])]
    def net(want, gpu, platform='darwin'):
        def open_(g):
            if not g: return S(one)
            if gpu is None: raise RuntimeError('no GPU')
            return gpu
        monkeypatch.setenv('CJKPDFOPT_DEVICE', want); monkeypatch.setattr(layout, '_open', open_); monkeypatch.setattr(layout.sys, 'platform', platform); return layout.Net()
    assert net('auto', None).run(x) is one                                  # GPU가 없다
    assert net('auto', S(None, bad=True)).run(x) is one                     # 돌다가 멈춘다
    assert net('auto', S(far), 'linux').run(x) is one                       # 결과가 CPU와 다르다
    assert net('cpu', S(far)).run(x) is one and net('auto', S(far)).run(x) is far
    with pytest.raises(RuntimeError): net('gpu', None)


def test_result_does_not_depend_on_jobs(tmp_path):
    f = _doc(tmp_path); a, b = (cli.convert(f, 'ja', jobs=j)[2] for j in (1, 2))
    assert len(a) == len(b) and all((p.img == q.img).all() for p, q in zip(a, b))


def test_runtime_telemetry_is_off():
    assert os.environ['ORT_DISABLE_TELEMETRY'] == '1'

def test_faint_dots_survive_only_next_to_letters():
    g = np.full((800, 800), 255, np.uint8)
    for y in range(60, 740, 60):
        for x in range(60, 700, 44): g[y:y + 34, x:x + 5] = 20; g[y:y + 5, x:x + 34] = 20; g[y + 29:y + 34, x:x + 34] = 20
    g[97:100, 80:83] = 180                                       # 루비의 탁점만큼 작고 흐린 점
    assert P.binarize(g)[96:101, 78:85].any()
    r = np.random.default_rng(0); n = g.copy()
    for x, y in r.integers(5, 790, (600, 2)):
        if (n[y - 3:y + 6, x - 3:x + 6] == 255).all(): n[y:y + 3, x:x + 3] = 180
    assert not (P.binarize(n) & (n == 180))[740:, :].any()       # 잡티가 깔린 종이

def _ruby(dakuten_y):
    ink = np.zeros((200, 260), bool)
    for y in (10, 110):
        for x in range(10, 210, 50): ink[y:y + 40, x:x + 40] = True
    ink[86:102, 52:68] = True                                     # 두 칸 사이에 걸친 루비 한 글자
    ink[86:102, 130:142] = True; ink[dakuten_y:dakuten_y + 4, 143:146] = True
    cells = lambda: [T.Cell(x, x + 40, x - 5, x + 45) for x in range(10, 210, 50)]
    L = [T.Line(0, 80, 10, 50, 10, 200, 40.0), T.Line(80, 200, 110, 150, 10, 200, 40.0)]
    for l in L: l.cells = cells()
    from types import SimpleNamespace
    return ink, SimpleNamespace(em=40.0, lines=L)

def test_ruby_is_not_cut_between_cells_or_lines():
    ink, b = _ruby(84); mv, gone = build.ruby_moves(ink, b)
    assert (1, 1) in mv or (1, 0) in mv
    assert gone[86:102, 52:68].all() and not gone[110:150].any() and not gone[:50].any()
    ink, b = _ruby(79); mv, gone = build.ruby_moves(ink, b)     # 줄 경계 위로 넘어간 탁점
    assert gone[79:83, 143:146].all() and any(k[0] == 1 and min(y for _, _, y in v) == 79 for k, v in mv.items())

def test_comma_merged_into_the_last_letter_is_seen():
    im = np.full((40, 48), 255, np.uint8); im[2:38, 2:36] = 0
    assert not build._dotted(im, 40)
    im[32:39, 41:45] = 0
    assert build._dotted(im, 40)

def test_word_gap_threshold_sits_between_two_groups():
    r = np.random.default_rng(1); x = np.r_[r.normal(.62, .03, 300), r.normal(1.02, .04, 120)]
    assert .7 < T.valley(x, .2, 1.3) < .92
    assert T.valley(r.normal(.6, .02, 400), .2, 1.3) is None

def test_batch_skips_results_and_repeats(tmp_path):
    for n in ('a.pdf', 'b.pdf', 'a.reflow.pdf'): (tmp_path / n).write_bytes(b'')
    f = lambda n: str(tmp_path / n)
    assert cli.expand([f('*.pdf')]) == ([f('a.pdf'), f('b.pdf')], [f('a.reflow.pdf')])
    assert cli.expand([f('a.pdf'), f('a.pdf'), f('b.pdf')]) == ([f('a.pdf'), f('b.pdf')], [])
    assert cli.expand([f('a.reflow.pdf')]) == ([f('a.reflow.pdf')], [])                 # 하나만 적으면 그대로 변환한다
    assert cli.expand([f('none*.pdf')]) == ([f('none*.pdf')], [])

def test_batch_output_names(tmp_path):
    assert cli.outputs(['x/a.pdf', 'y/b.pdf'], None, True) == ['x/a.reflow.pdf', 'y/b.reflow.pdf']
    assert cli.outputs(['x/a.pdf', 'y/b.pdf'], 'out', True) == [os.path.join('out', 'a.reflow.pdf'), os.path.join('out', 'b.reflow.pdf')]
    assert cli.outputs(['x/a.pdf'], 'c.pdf', False) == ['c.pdf']
    assert cli.outputs(['x/a.pdf'], str(tmp_path), False) == [str(tmp_path / 'a.reflow.pdf')]
    with pytest.raises(FileExistsError): cli.outputs(['x/a.pdf', 'y/a.pdf'], 'out', True)
    with pytest.raises(NotADirectoryError): cli.outputs(['x/a.pdf', 'y/b.pdf'], 'c.pdf', True)

def test_batch_goes_on_after_a_broken_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('LC_ALL', 'en_US.UTF-8')
    src = pdf(tmp_path, KO, 'korea', n=2); a, b, c = (tmp_path / n for n in ('1.pdf', '2.pdf', '3.pdf'))
    a.write_bytes(Path(src).read_bytes()); b.write_bytes(b'not a pdf'); c.write_bytes(Path(src).read_bytes()); out = tmp_path / 'out'
    with pytest.raises(SystemExit) as e: cli.main([str(a), str(b), str(c), '-l', 'ko', '-o', str(out), '--jobs', '1'])
    assert e.value.code == 1 and sorted(p.name for p in out.iterdir()) == ['1.reflow.pdf', '3.reflow.pdf']
    t = capsys.readouterr().out; assert 'converted 2 of 3 files' in t and str(b) in t
    cli.main([str(a), str(c), '-l', 'ko', '--jobs', '1']); assert 'converted 2 of 2 files' in capsys.readouterr().out
