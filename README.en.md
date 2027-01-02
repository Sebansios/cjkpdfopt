# cjkpdfopt

[한국어](README.md) | English | [日本語](README.ja.md) | [简体中文](README.zh.md)

cjkpdfopt rearranges the body text of a PDF to fit the screen of an e-reader, phone or tablet.

<p align="center">
  <a href="https://pdf.sebansios.com/?lang=en"><img src="docs/assets/try-en.svg" alt="Try it on the web" height="64"></a><br>
  <a href="https://pdf.sebansios.com/?lang=en"><b>pdf.sebansios.com</b></a><br>
  Converts in your browser, with nothing to install. Your PDFs are not sent anywhere.
</p>

When an A4 or A5 PDF is shown one page at a time on a 6-inch screen, the text is too small to read comfortably. cjkpdfopt cuts each character out of the page image and breaks the lines again to fit the width of the screen, so you can read without zooming or panning.

Inspired by [k2pdfopt](https://www.willus.com/k2pdfopt/), but uses none of its code.

![Left: a two-column source page. Right: two pages of converted output](docs/assets/demo.png)

Left: one page of the source. Right: two pages of the output. (Sample text: "I Am a Cat" by Natsume Soseki)

- It converts Chinese, Japanese, Korean and English documents, including vertical text.
- It converts both scanned PDFs, where each page is an image, and PDFs that contain their characters as text.
- It does not use OCR. It moves the images of the characters, so no character is misrecognised and replaced by another, and Han characters missing from Unicode, Khitan script and Tangut script keep their original shapes.

## Installation and usage

Python 3.11 or later is required.

```sh
pip install git+https://github.com/Sebansios/cjkpdfopt
cjkpdfopt book.pdf -l ja
```

This creates `book.reflow.pdf` in the same folder. Copy that file to your device.

After `-l`, give the language of the document: `zh` for Chinese, `ja` for Japanese, `ko` for Korean, `en` for English.

You can also convert several PDF files at once. This command converts every PDF file in the current folder, one after another, and saves the results in the `output` folder:

```sh
cjkpdfopt *.pdf -l ja -o output/
```

The language and settings apply to every file, so convert documents in different languages separately. Without `-o`, each result is saved in the same folder as its source. Files whose names end in `.reflow.pdf` are treated as already converted and skipped. If a file cannot be converted, the rest are still converted, and the names of the failed files are listed at the end.

On the first run, it downloads a model that finds the body text, titles and figures on a page (PP-DocLayoutV4, about 137 MB) from Hugging Face. Conversion runs only on your computer, and your PDFs are not sent anywhere. ONNX Runtime, which runs the model, can send usage statistics to Microsoft; cjkpdfopt turns this off.

## Settings

| Setting | Example | Default |
|---|---|---|
| Pages to convert | `--pages 10-40,55` | all pages |
| Output file name | `-o output.pdf` | `<input>.reflow.pdf` |
| Output folder | `-o output/` | same folder as the source |
| Device screen | `--screen 1264x1680 --ppi 300` | 1072x1448, 300 ppi (Kindle Paperwhite, 10th generation) |
| Text size | `--font-pt 12` | 10.5 |
| Line spacing | `--leading 1.8` | 1.62 |
| Margin (mm) | `--margin-mm 5` | 3.2 |
| Position of footnotes | `--footnotes bottom` | `after` (after the paragraph) |
| Original page numbers | `--page-numbers keep` | `remove` |
| Book and chapter titles in the margins | `--running-heads keep` | `remove` |
| Direction of vertical documents | `--direction horizontal` | kept vertical |
| Device for page analysis | `--device cpu` | `auto` (the GPU if there is one) |
| Number of pages processed at once | `--jobs 2` | 3 |

Footnotes can go after the paragraph (`after`), at the bottom of the screen (`bottom`) or at the end of the document (`end`), or be left out (`remove`). With `keep`, page numbers and the book or chapter titles repeated in the margins appear on every screen, in the same position as in the source.

The layout model runs on the GPU, or on the CPU if no GPU can be used. `--device gpu` or `--device cpu` restricts it to one of them. The results are almost the same either way: across 69 sample documents, 8 of 1,228 output pages had very small differences in the position or size of characters, and every line break was the same.

If you run out of memory, lower `--jobs`. Each page being processed uses about 0.7 GB.

## Output

- Documents with several columns become a single column.
- Paragraphs split across pages are joined again.
- The spacing between headings, quotations and paragraphs stays in proportion to the source.
- Page numbers and running heads are removed, and footnotes are placed after the body paragraphs of their page, in smaller text. Both can be changed in the settings.
- Tables, figures and formulas set on their own lines are kept whole, each as one image.
- Tilted scans are straightened, and background stains and the shadow along the binding are removed. Some may remain.
- Lines are broken so that a full stop or closing bracket does not start a line.
- Underlines and side lines (wavy, double and dotted ones too), emphasis dots and ruby stay with their characters when lines are broken again.
- Text made of short lines, such as tables of contents, examples and verse, keeps its line breaks. In dictionaries and indexes, each entry starts on a new line.
- In documents from Taiwan and Hong Kong, where punctuation sits in the centre of its square, it stays there.

When the conversion ends, it checks whether any part of the source's characters is missing from the output and tells you. It cannot detect body text that it mistook for a running head or a figure.

## Limitations

- Woodblock-printed books and their facsimiles are not supported.
- You cannot search or copy text in the output PDF. It has no table of contents either.
- In scanned Korean documents, spacing may be wrong where a line ended in the source. The image alone does not show whether that point is between two words or inside one.
- Documents that place text around the page, such as slides and tree diagrams, do not keep their original layout.
- Tables without vertical rules may be mistaken for body text, which mixes up their cells.
- Emphasis dots and side lines occasionally attach to a neighbouring character or go missing.
- Tables larger than the screen are scaled down to fit, so their text gets smaller.
- When vertical text is turned horizontal, Latin letters, kanbun reading marks and notes set as two small lines within one line may stay rotated by 90 degrees.
- It has been tested only on macOS (Apple Silicon), not on Windows or Linux. On systems other than macOS, it therefore analyzes the first page on both the GPU and the CPU, and uses the CPU if the results differ or the GPU is slower.

## Accuracy

I took 202 pages from 71 documents that had not been used in development, turned each page into an image, and converted them. I then compared the results with the text stored in the PDFs. The documents are in Chinese, Japanese, Korean and English, and contain 5,061 new line breaks. Documents whose text was missing or corrupt were left out.

| Error | Count |
|---|---|
| A character split across two lines | 5 (0.10%) |
| A full stop or closing bracket at the start of a line, or an opening bracket at the end | 28 (0.55%) |
| A Latin word broken without a hyphen | 31 (0.61%) |

Most of these documents have no scanning noise, so real scans may contain more errors. Scanned PDFs have no text to compare with, so I converted one page from each of more than 100 scanned books and checked them by eye while fixing problems.

Converting a 350-page scanned PDF took about 6.5 minutes on an Apple M2 Mac, using the GPU.

## Development

```sh
git clone https://github.com/Sebansios/cjkpdfopt
cd cjkpdfopt
pip install -e '.[dev]'
python -m pytest
```

To test on a batch of your own PDFs, put them in `corpus/dev/` and run `python scripts/run_suite.py dev`. File names must start with `ko_`, `ja_`, `zh_` or `en_`. The documents used in development are copyrighted and are not in this repository.

## License

[AGPL-3.0](LICENSE). The licenses of the libraries and the model are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
