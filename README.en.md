# cjkpdfopt

[한국어](README.md) | English

Reflows Korean, Japanese and Chinese PDFs for e-reader screens. It takes scans and digital PDFs, horizontal or vertical.

There is no OCR and no font substitution. The original glyph images are cut out and set into new lines, so rare Han characters, Khitan and Tangut script keep their shapes.

Inspired by [k2pdfopt](https://www.willus.com/k2pdfopt/). It does not use k2pdfopt's code.

![A skewed two-column scan reflowed onto two e-reader screens](docs/assets/demo.png)

Left: source page. Right: two output screens. The text is Natsume Soseki's "I Am a Cat", rendered to look like a scan.

## Usage

Requires Python 3.11 or later.

```sh
pip install git+https://github.com/Sebansios/cjkpdfopt
cjkpdfopt book.pdf -o book.reflow.pdf -l ja
```

The first run downloads the PP-DocLayoutV4 layout model (about 137 MB) from Hugging Face. After that it works offline, and documents never leave your machine. To use a copy you already have, set `CJKPDFOPT_MODEL` to its path.

`-l` is the main language of the document (`ko`, `ja`, `zh`, `en`). It selects the spacing and line-breaking rules.

| Option | Meaning | Default |
|---|---|---|
| `--pages 10-40,55` | Convert some pages only | all |
| `--direction horizontal` | Turn vertical text into horizontal text | `keep` |
| `--screen 1072x1448 --ppi 300` | Device screen | Kindle Paperwhite (10th gen) |
| `--font-pt 10.5 --leading 1.62 --margin-mm 3.2` | Text size, line height, margin | as shown |
| `--jobs 3` | Pages read in parallel, about 0.7 GB of memory each | 3 |

## What it does

1. Cleans the background, deskews, turns sideways pages upright, removes gutter shadows
2. Separates body text, titles, footnotes, tables and figures, and finds the reading order
3. Splits lines into characters; a small classifier recognises punctuation classes
4. Sets the characters on new screens with line-breaking rules, word spacing, indents, ruby and emphasis dots
5. Checks the ink: counts every text pixel of the source that is missing from the output

Tables, figures and formulas are kept as images. Running heads and page numbers are removed.

## Limits

- Woodblock prints and facsimiles of old books are out of scope.
- The output has no text layer or table of contents, so it cannot be searched or copied.
- In scanned Korean, a line end may or may not be a word boundary. Those places get a half-width space.
- Slides and other pages where position carries meaning lose their layout.
- Large tables are scaled down to the screen, so their text gets small.
- In vertical-to-horizontal conversion, warichu, kanbun marks, `〳〵` and some Latin letters may stay rotated.
- Tested on macOS (Apple Silicon) only. Windows and Linux are untested.

## Measurements

Nine digital PDFs used in development were rasterised, processed like scans and compared with their real text. They are cleaner than real scans.

| Measure | Result |
|---|---|
| Cell boundaries that cut through a character | 0.80% (364/45,527) |
| Line breaks inside a character | 0.49% (8/1,628) |
| Line-breaking rule violations | 0.61% (10/1,628) |

On 14 unseen documents, judged by eye on the first eight screens of the first run, 10 read like a book and 4 were readable with flaws. A 350-page scanned book took about 12 minutes on an 8-core Mac.

## Tests

```sh
pip install -e '.[dev]'
python -m pytest
```

`scripts/run_suite.py` and `scripts/score.py` run on PDFs you put in `corpus/<set>/`, with names starting with `ko_`, `ja_`, `zh_` or `en_`. The development samples are copyrighted and not included.

## Licence

[AGPL-3.0](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the libraries and the model.
