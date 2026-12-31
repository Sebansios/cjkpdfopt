# Changelog

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change options or output.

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
