"""영역 모형 파일을 찾고, 없으면 한 번 내려받는다."""
from __future__ import annotations
from pathlib import Path
import hashlib, os, sys, tempfile, urllib.request

REV = 'beb3488e0d7f3a3610d5dc9c2277de8fbdf40d1c'
URL = f'https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/{REV}/inference.onnx'
SHA256 = '47e158c877ba082674a00463e01a52aa84917f3ba5a2c77731688c85eb4b6e75'
SIZE = 136832715

def cache_dir():
    if sys.platform == 'darwin': base = Path.home() / 'Library/Caches'
    elif os.name == 'nt': base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local')
    else: base = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return base / 'cjkpdfopt'

def path(note=None):
    """쓸 모형의 경로. CJKPDFOPT_MODEL, 저장소의 models/, 캐시 순으로 찾는다."""
    e = os.environ.get('CJKPDFOPT_MODEL')
    if e:
        if not Path(e).is_file(): raise FileNotFoundError(f'CJKPDFOPT_MODEL: {e}')
        return Path(e)
    local = Path(__file__).resolve().parents[2] / 'models/v4.onnx'
    if local.is_file(): return local
    f = cache_dir() / f'pp-doclayoutv4-{REV[:8]}.onnx'
    if f.is_file() and f.stat().st_size == SIZE: return f
    return download(f, note)

def download(f, note=None):
    f.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=f.parent, suffix='.part'); h = hashlib.sha256(); n = 0; mark = 0
    try:
        with os.fdopen(fd, 'wb') as o, urllib.request.urlopen(urllib.request.Request(URL, headers={'User-Agent': 'cjkpdfopt'}), timeout=60) as r:
            while b := r.read(1 << 20):
                o.write(b); h.update(b); n += len(b)
                if note and n * 10 // SIZE > mark: mark = n * 10 // SIZE; note(n, SIZE)
        if h.hexdigest() != SHA256: raise RuntimeError(f'model checksum mismatch: {URL}')
        os.replace(tmp, f)
    except BaseException:
        if os.path.exists(tmp): os.unlink(tmp)
        raise
    return f
