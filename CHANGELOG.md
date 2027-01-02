# Changelog

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change options or output.

## 0.4.1 - 2027-01-02

### Fixed
- When vertical text is converted with `--direction horizontal`, side lines and wavy lines are turned with the text and placed under their characters. They used to stand upright across the characters and widen the line spacing.
- In the same conversion, Chinese emphasis dots are placed under the characters, and bopomofo tone marks stay with their own character.

## 0.4.0 - 2027-01-02

### Added
- Side lines (single, double, dotted, dashed, wavy and zigzag, on either side of the text), emphasis dots and ruby stay with the characters they belong to when lines are broken again, and lines stay joined across characters.
- Punctuation centred in its square, as in Taiwan and Hong Kong, is recognised and keeps its place. The space after punctuation is measured in each document instead of using fixed values.
- Notes set as two small lines within one line are not broken in the middle.
- `scripts/evaluate.py` scores conversions against the text in the PDF, and `scripts/make_cases.py` makes test pages for side lines, dots, ruby, bopomofo and other typographic elements.

### Changed
- The punctuation classifier was retrained. Colons and semicolons in vertical text, centred punctuation and curly quotes are recognised more often.
- Scans with very small type are read at up to twice their resolution.

### Fixed
- Lists, examples, verse and tables of contents made of short lines keep their line breaks. In dictionaries and indexes, each entry starts on a new line.
- Paragraphs whose lines were detected as separate regions are put back together.
- A chapter number standing alone at the start of a vertical page is no longer dropped as a page number.
- A closing quotation mark or parenthesis followed by a comma no longer starts a line.
- The space between two Latin words is kept when the source broke the line there.
- Closely spaced characters that overlap are cut between their strokes.
- Paragraphs containing words stacked in two columns, such as Khitan small script, are no longer enlarged.
- Pages stored as rotated images are read at the right resolution.

## 0.3.0 - 2027-01-01

### Added
- Several PDF files can be converted with one command, e.g. `cjkpdfopt *.pdf -l ja -o output/`. Results of earlier runs (`*.reflow.pdf`) are skipped, and a file that cannot be converted does not stop the rest; the exit code is then 1.
- `-o` accepts a folder. It is created if it does not exist.

## 0.2.1 - 2027-01-01

### Fixed
- Korean scans: word spaces are measured from the distance between character centres as well as the blank between them, so typefaces with wide letter spacing no longer get false spaces inside words. Fewer true spaces are missed.
- Korean scans: a comma or full stop merged with the last character of a source line is recognised, and the space after it is kept.
- Japanese: furigana longer than its base text is no longer cut between two characters.
- Japanese: the voicing marks of furigana that touch the previous line stay with their own character.
- Small faint strokes next to characters, such as the voicing marks of furigana, are no longer removed as scanner noise.

## 0.2.0 - 2027-01-01

### Added
- The layout model runs on the GPU when there is one. `--device auto|gpu|cpu` selects the device.
- `--footnotes after|bottom|end|remove` chooses where footnotes go.
- `--page-numbers keep` and `--running-heads keep` show the original page numbers and running heads on every screen.

### Changed
- The spacing between headings, quotations and paragraphs follows the source.
- Characters on several pages are split at the same time, up to `--jobs` pages.
- ONNX Runtime usage statistics are turned off.
- ONNX Runtime 1.24.4 or later is required.

### Fixed
- Line-end hyphens in narrow Latin type are no longer left inside words.

## 0.1.0 - 2026-12-30

First release.
