"""글꼴로 만든 작은 문서와 손으로 만든 잉크로 도는 빠른 시험."""
import os, sys
from pathlib import Path
import numpy as np, pymupdf, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cjkpdfopt import cli, page as P, text as T, flow as F, build, layout, marks as M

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


@pytest.mark.parametrize('turn', [90, 180, 270])
def test_unrotate_keeps_the_crop_box(turn):
    d = pymupdf.open(); p = d.new_page(width=300, height=420)
    p.draw_rect((40, 50, 90, 70), fill=(0, 0, 0)); p.draw_rect((200, 330, 220, 390), fill=(0, 0, 0))
    p.set_cropbox((30, 20, 260, 405)); p.set_rotation(turn)
    g = lambda: (lambda x: np.frombuffer(x.samples, np.uint8).reshape(x.h, x.stride)[:, :x.w].astype(int))(d[0].get_pixmap(colorspace='gray'))
    a = g(); P.unrotate(d[0]); b = g()
    assert d[0].rotation == 0 and a.shape == b.shape and abs(a - b).mean() < 1

def _ruled(gap, mark, n=5, e=40):
    """네모 글자로 된 글줄 n개와, 줄 아래 mark만큼 떨어져 그은 선. 글줄 사이는 gap."""
    ink = np.zeros((20 + n * (e + gap) + 20, 700), bool)
    for i in range(n):
        y = 20 + i * (e + gap)
        for x in range(20, 660, 44): ink[y:y + e, x:x + 38] = True
        if mark is not None: ink[y + e + mark:y + e + mark + 3, 20:150] = True
    return ink

def test_line_marks_follow_the_side_the_others_are_on():
    L, em = T.find_lines(_ruled(30, 14))                            # 마지막 줄 아래의 선은 누구의 것인지 분명하다
    assert len(L) == 5 and all(l.y1 > l.b1 + 14 for l in L) and all(abs(l.y0 - l.b0) < 16 for l in L[1:])

def test_spaced_marks_are_not_a_line_of_their_own():
    ink = _ruled(34, None)
    for i in range(4):
        for x in range(30, 400, 44): ink[20 + i * 74 + 48:20 + i * 74 + 65, x:x + 17] = True
    assert len(T.find_lines(ink)[0]) == 5

def _block(ink, side=1, vertical=False):
    import types
    L, em = T.find_lines(ink)
    for l in L:
        l.cells = [T.Cell(float(a), float(b), 0, 0) for a, b in T.runs(ink[int(l.b0):int(l.b1)].any(0))]
        for c, d in zip(l.cells, l.cells[1:]): c.cut1 = d.cut0 = (c.x1 + d.x0) / 2
        l.cells[-1].cut1 = ink.shape[1]
    return types.SimpleNamespace(lines=L, em=em, side=side, vertical=vertical)

def test_an_underline_cut_by_the_line_boundary_stays_whole():
    ink = _ruled(30, 14); b = _block(ink); b.lines[0].y1 = b.lines[1].y0 = 20 + 40 + 15             # 경계가 선의 가운데를 지난다
    moves, gone = build.ruby_moves(ink, b)
    assert {q for q, _ in moves} == {0} and gone[74:77, 20:149].all() and not gone[20 + 70:].any()

def test_side_of_lines_is_read_from_the_page():
    import cv2
    for mark, want in ((6, 1), (22, -1)):
        ink = _ruled(30, mark); ink[:18] = False; n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8)); own = np.zeros(n, int); own[0] = -9
        if want < 0: ink = ink[:-45]; n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8)); own = np.zeros(n, int); own[0] = -9
        assert build._side(st, own, [0], 40., 0) == want

def test_bent_line_is_followed():
    ink = np.zeros((90, 1000), bool)
    for i, x in enumerate(range(20, 960, 44)): y = 20 + int(14 * max(0, 1 - i / 7) ** 2); ink[y:y + 38, x:x + 36] = ink[y:y + 38, x:x + 36] | True; ink[y + 8:y + 30, x + 8:x + 28] = False
    L, em = T.find_lines(ink); l = L[0]; T.segment(l, ink, None, 'ja')
    y = [l.ref[0] * (c.x0 + c.x1) / 2 + l.ref[1] + c.bend - (20 + 14 * max(0, 1 - i / 7) ** 2 + 19) for i, c in enumerate(l.cells)]
    assert len(l.cells) == 22 and max(map(abs, y)) < 3 and any(c.bend for c in l.cells)

def test_two_row_note_is_not_broken():
    ink = np.zeros((60, 700), bool)
    for x in [*range(20, 190, 44), *range(300, 660, 44)]: ink[10:48, x:x + 36] = True
    for x in range(200, 280, 22): ink[10:27, x:x + 17] = ink[31:48, x:x + 17] = True
    l = T.find_lines(ink)[0][0]; T.segment(l, ink, None, 'zh'); q = [c for c in l.cells if 205 < c.x0 < 285]
    assert q and not any(c.brk for c in q)

def test_english_scan_converts(tmp_path):
    w, info, out, st = cli.convert(pdf(tmp_path, 'The quick brown fox jumps over the lazy dog while the river runs on. ', 'helv', raster=True), 'en')
    assert out and st['px_lost'] == 0

def _scan(tmp_path, w, h, size, turn=False):
    """네모 글자가 찍힌 스캔 이미지 한 장을 148x210mm 쪽에 넣은 PDF. turn이면 이미지를 눕혀 담고 쪽에서 세운다."""
    import cv2
    g = np.full((h, w), 255, np.uint8)
    for y in range(h // 10, h * 9 // 10, int(size * 1.8)):
        for x in range(w // 10, w * 9 // 10, int(size * 1.1)):
            g[y:y + size, x:x + size] = 0; a = max(2, size // 5); g[y + a:y + size - a, x + a:x + size - a] = 255; g[y + size // 2, x:x + size] = 0
    d = pymupdf.open(); p = d.new_page(width=420, height=595)
    f = tmp_path / f'{w}{turn}.png'; cv2.imwrite(str(f), np.rot90(g, 1) if turn else g)
    p.insert_image(p.rect, filename=str(f), rotate=270 if turn else 0, keep_proportion=False)
    return d

def test_resolution_of_an_image_lying_on_its_side(tmp_path):
    a, b = (P.load(_scan(tmp_path, 1700, 2400, 40, t), 0).raw.shape for t in (False, True))
    assert max(abs(x - y) for x, y in zip(a, b)) < 20

def test_small_type_is_enlarged(tmp_path):
    a, b = P.load(_scan(tmp_path, 1280, 1800, 16), 0), P.load(_scan(tmp_path, 1280, 1800, 40), 0)
    assert max(a.raw.shape) > 1.5 * max(b.raw.shape) and a.raw.shape == a.ink.shape == a.rgb.shape[:2]

def test_two_ordinary_letters_are_not_a_tall_one():
    ink = np.zeros((120, 700), bool)
    for y in (10, 62):
        for x in range(20, 660, 44): ink[y:y + 40, x:x + 38] = True
    L, em = T.find_lines(ink); assert len(L) == 2 and not T.tall_heads(L, ink, em)

def test_split_colon_is_joined_but_not_an_ellipsis():
    import types
    def line(xs):
        g = np.full((40, 400), 255, np.uint8)
        for x in xs: g[17:23, x:x + 6] = 0
        return types.SimpleNamespace(em=40., b0=0., b1=40., cells=[T.Cell(float(x), x + 6., x - 4., x + 10., kind=M.DOT) for x in xs]), g
    l, g = line([100, 116]); build.rejoin(l, g); assert len(l.cells) == 1 and l.cells[0].kind == M.STOP and l.cells[0].x1 == 122
    l, g = line([100, 113, 126]); build.rejoin(l, g); assert len(l.cells) == 3

def _works(*boxes, atomic=()):
    """가로 줄만 있는 가짜 쪽. 상자마다 (x0, y0, [줄 길이…])이고 글자 크기는 40, 줄 사이는 60."""
    import types
    B = [layout.Block('text', 'body', 1, (x, y, x + max(w), y + 60 * len(w))) for x, y, w in boxes] + [layout.Block('image', 'atomic', 1, b) for b in atomic]
    for b, (x, y, w) in zip(B, boxes): b.em = 40.; b.vertical = False; b.crop = b.box; b.lines = [types.SimpleNamespace(x0=0., x1=float(v)) for v in w]
    for b in B[len(boxes):]: b.vertical = False; b.crop = b.box; b.lines = []; b.em = 40.
    return types.SimpleNamespace(blocks=B, shape=(2000, 1400), em=40.)

def test_short_lines_are_not_joined():
    full = (100, 100, [1000] * 5); short = (140, 420, [80, 80, 80])
    narrow = lambda w: build._narrow(w, build._columns(w, False)[1])
    assert narrow(_works(full, short)) == {1}
    assert narrow(_works(full, (140, 420, [900, 900, 500]))) == set()                       # 조금 들여 쓴 인용문
    assert narrow(_works(full, (100, 420, [500, 500, 500, 300]), atomic=[(640, 420, 1100, 660)])) == set()      # 그림 옆으로 흘린 글

def test_dictionary_entries_start_new_lines():
    hang = [(100, 100 + 140 * i, [800, 300]) for i in range(3)]; w = _works(*hang, (100, 600, [700, 760, 790, 720]))
    for b in w.blocks[:3]: b.lines[1].x0 = 32.
    find = lambda w: build._entries(w, build._columns(w, False)[1])
    assert find(w) == {3}
    for b in w.blocks[:3]: b.lines[1].x0 = 0.
    assert find(w) == set()                                                                    # 들여 쓴 줄이 없는 보통 글

def test_closing_quote_with_comma_never_starts_a_line():
    import types
    ink = np.zeros((40, 40), bool); ink[4:12, 2:5] = ink[4:12, 7:10] = True; ink[28:38, 18:22] = True
    line = types.SimpleNamespace(em=40., ref=(0., 20.), b0=0.); cell = types.SimpleNamespace(x0=0, x1=24)
    assert T._stop_first(ink, cell, line)
    assert not T._stop_first(ink[::-1], cell, line)

def test_regions_split_line_by_line_are_gathered():
    B = [layout.Block('text', 'body', 1, (100, 100 + 60 * i, 1000, 140 + 60 * i)) for i in range(6)]; own = np.repeat(np.arange(6), 3)
    build._stack(B, own, 40., False)
    assert set(own) == {0} and B[0].box == (100, 100, 1000, 440) and all(b.role == 'drop' for b in B[1:])

def test_overlapping_letters_are_cut_between_strokes():
    ink = np.zeros((40, 200), bool)
    for i in range(4): x = 10 + 36 * i; ink[2:38, x + 2:x + 34] = True; ink[18:21, x:x + 38] = True; ink[4:16, x + 6:x + 30] = ink[24:36, x + 6:x + 30] = False; ink[18:21, x + 34:x + 38] = False; ink[8 + 4 * (i % 2), x + 30:x + 37] = True
    assert len(T._overlaps(ink, ink.sum(0), [(10, 154)], 36.)) >= 1

def test_dots_under_letters_stay_with_their_own_line():
    import cv2
    ink = np.zeros((400, 700), bool)
    for y in (20, 90, 160, 230):
        for x in range(20, 660, 44): ink[y:y + 38, x:x + 36] = True
        ink[y + 45:y + 52, 34:41] = True
    for want, im in ((1, ink), (-1, ink[::-1])):
        n, lab, st, _ = cv2.connectedComponentsWithStats(im.astype(np.uint8)); own = np.zeros(n, int); own[0] = -9
        assert build._dots(st, own, [0], 40., 0) == want

def test_side_lines_are_found_and_ruby_is_not():
    import types
    e = 40; ink = np.zeros((120, 600), bool); ink[50:90, 20:580] = True
    ink[36:38, 20:180] = True                                                                     # 곧은 줄
    for x in range(220, 380): y = 34 + round(3 * np.sin(x / 5)); ink[y:y + 3, x] = True           # 물결줄
    for x in range(420, 570, 20):                                                                 # 루비
        for y in (28, 34, 40): ink[y:y + 2, x:x + 14] = True
        ink[28:42, x + 6:x + 8] = True
    l = types.SimpleNamespace(b0=48., b1=92., x0=20, x1=580); b = types.SimpleNamespace(em=e, lines=[l], vertical=True)
    found, gone = build.side_lines(ink, b)
    assert len(found[0]) == 2 and gone[36:38, 20:180].all() and not gone[:, 400:].any() and not gone[48:].any()

@pytest.mark.parametrize('wavy', [False, True])
def test_side_lines_lie_down_in_horizontal_output(tmp_path, wavy):
    import cv2
    d = pymupdf.open(); p = d.new_page(width=420, height=595); s = '山川草木花鳥風月春夏秋冬東西南北天地人和'
    for c in range(10):
        x = 350 - 26 * c
        for i in range(32): p.insert_text((x, 70 + 14.5 * i), s[(i + 3 * c) % 20], fontname='japan', fontsize=14)
        if c % 3 == 0:
            y0, y1 = 58 + 14.5 * 4, 58 + 14.5 * 12
            if wavy: p.draw_polyline([(x + 17 + 1.2 * np.sin(y / 1.2), y) for y in np.arange(y0, y1, .3)], width=.6)
            else: p.draw_line((x + 17, y0), (x + 17, y1), width=.8)
    x = p.get_pixmap(dpi=300); e = pymupdf.open(); e.new_page(width=420, height=595).insert_image(p.rect, pixmap=x); f = str(tmp_path / 'v.pdf'); e.save(f)
    works, info, out, st = cli.convert(f, 'ja', direction='horizontal')
    assert info['vertical'] and st['px_lost'] == 0
    tall = wide = 0
    for o in out:
        st_ = cv2.connectedComponentsWithStats((o.img < 128).astype(np.uint8), connectivity=8)[2][1:]
        em = np.percentile(st_[:, 3], 95); tall += ((st_[:, 3] > 2 * em) & (st_[:, 2] < .5 * em)).sum(); wide += ((st_[:, 2] > 2 * em) & (st_[:, 3] < .5 * em)).sum()
    assert tall == 0 and wide >= 3
