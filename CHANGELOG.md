# Changelog

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change options or output.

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
