# cjkpdfopt

[한국어](README.md) | [English](README.en.md) | [日本語](README.ja.md) | 简体中文

cjkpdfopt 是一个按照电子书阅读器、手机和平板电脑的屏幕尺寸重新排列 PDF 正文的程序。

<p align="center">
  <a href="https://pdf.sebansios.com/?lang=zh"><img src="docs/assets/try-zh.svg" alt="在线试用" height="64"></a><br>
  <a href="https://pdf.sebansios.com/?lang=zh"><b>pdf.sebansios.com</b></a><br>
  无需安装，直接在浏览器中转换，不会向外部发送 PDF。
</p>

在 6 英寸屏幕上整页显示 A4 或 A5 大小的 PDF 时，文字太小，不便阅读。cjkpdfopt 从页面图像中逐个切出文字，再按屏幕宽度重新换行，因此无需放大或左右拖动即可阅读。

本项目受 [k2pdfopt](https://www.willus.com/k2pdfopt/) 启发，但未使用其代码。

![左侧为双栏的原页面，右侧为转换后的两页](docs/assets/demo.png)

左侧是原 PDF 的一页，右侧是转换后的两页。（示例文字：夏目漱石《我是猫》日文原文）

- 可转换中文、日文、韩文和英文文档，也支持竖排。
- 既可转换整页都是图像的扫描 PDF，也可转换文字以文本形式保存的 PDF。
- 不使用文字识别（OCR），而是直接搬移文字的图像。因此不会因误识而变成别的字，Unicode 未收录的汉字以及契丹文、西夏文也能保持原来的字形。

## 安装与使用

需要 Python 3.11 或更高版本。

```sh
pip install git+https://github.com/Sebansios/cjkpdfopt
cjkpdfopt book.pdf -l zh
```

程序会在同一文件夹中生成 `book.reflow.pdf`，将该文件放入设备即可。

`-l` 后面填写文档的语言：中文为 `zh`，日文为 `ja`，韩文为 `ko`，英文为 `en`。

也可以一次转换多个 PDF 文件。以下命令会依次转换当前文件夹中的所有 PDF 文件，并将结果保存到 `output` 文件夹：

```sh
cjkpdfopt *.pdf -l zh -o output/
```

语言和设置对所有文件统一生效，因此不同语言的文档请分开转换。不指定 `-o` 时，结果保存在原文件所在的文件夹中。文件名以 `.reflow.pdf` 结尾的文件视为已转换，会被跳过。如果某个文件无法转换，程序仍会继续转换其余文件，并在最后列出转换失败的文件名。

首次运行时，程序会从 Hugging Face 下载一个用于检测页面中正文、标题和图片区域的模型（PP-DocLayoutV4，约 137 MB），只需下载一次。转换只在运行程序的电脑上进行，不会向外部发送 PDF。运行模型的 ONNX Runtime 带有向 Microsoft 发送使用统计的功能，cjkpdfopt 会将其关闭。

## 设置

| 项目 | 示例 | 默认值 |
|---|---|---|
| 要转换的页 | `--pages 10-40,55` | 全部 |
| 输出文件名 | `-o output.pdf` | `原文件名.reflow.pdf` |
| 输出文件夹 | `-o output/` | 原文件所在的文件夹 |
| 设备屏幕 | `--screen 1264x1680 --ppi 300` | 1072x1448，300 ppi（Kindle Paperwhite 第 10 代） |
| 字号 | `--font-pt 12` | 10.5 |
| 行距 | `--leading 1.8` | 1.62 |
| 页边距（mm） | `--margin-mm 5` | 3.2 |
| 脚注位置 | `--footnotes bottom` | `after`（段落之后） |
| 原 PDF 的页码 | `--page-numbers keep` | `remove`（去除） |
| 书名和章名（页眉、页脚） | `--running-heads keep` | `remove`（去除） |
| 竖排文档的方向 | `--direction horizontal` | 保持竖排 |
| 分析文档所用的设备 | `--device cpu` | `auto`（有 GPU 时用 GPU） |
| 同时处理的页数 | `--jobs 2` | 3 |

脚注可以放在段落之后（`after`）、屏幕底部（`bottom`）或文档末尾（`end`），也可以去除（`remove`）。页码以及页眉、页脚中的书名和章名设为 `keep` 时，会在每一屏的相同位置显示。

文档分析模型在 GPU 上运行，无法使用 GPU 时改用 CPU。可以用 `--device gpu` 或 `--device cpu` 指定只用其中一种。两者的结果几乎相同：转换 69 份样本进行比较，1,228 页中有 8 页的文字位置或大小有极细微的差异，换行位置全部相同。

内存不足时，请减小 `--jobs` 的值。同时处理的每一页约占用 0.7 GB 内存。

## 转换结果

- 多栏文档会变为单栏。
- 因换页而断开的段落会重新连接。
- 标题、引文和段落之间的间距按原 PDF 的比例保留。
- 页眉、页脚和页码会被去除，脚注放在该页正文段落结束之后，字号小于正文。两者都可以在设置中更改。
- 表格、图片和单独成行的公式不作拆分，各自作为一幅图像放入。
- 倾斜的扫描页会被校正，背景污渍和装订线一侧的阴影会被清除，但可能有少量残留。
- 换行时避免句号或右括号出现在行首。

转换结束后，程序会检查原 PDF 的文字在结果中是否有缺失，并显示检查结果。但如果正文被误判为页眉或图片，则无法检测出来。

## 局限

- 不支持木刻本及其影印本。
- 转换后的 PDF 不能搜索或复制文字，也没有目录。
- 对于扫描的韩文文档，原 PDF 换行处的空格可能有误，因为仅凭图像无法判断该处是在两个词之间还是在一个词的中间。
- 幻灯片、谱系图等将文字分散布置在页面各处的文档，无法保持原来的布局。
- 大于屏幕的表格会缩小以适应屏幕，因此文字会变小。
- 将竖排改为横排时，拉丁字母、日文的汉文训读符号和双行小注可能仍然横倒 90 度。
- 仅在 macOS（Apple Silicon）上测试过，未在 Windows 和 Linux 上测试。因此在 macOS 以外的系统上，程序会先用 GPU 和 CPU 各分析一次第一页，如果结果不同或 GPU 更慢，就使用 CPU。

## 准确度

选取 14 份截至当时未用于开发的文档进行转换，并逐份目视检查了结果的前 8 页。其中 10 份可以顺畅阅读；另外 4 份有文字被切开或布局错乱之处，但内容仍可读懂。

此外，将 9 份文字以文本形式保存的 PDF 转为图像后再进行转换，并将 1,633 处新的换行与原来的文本作了比较。这 9 份文档曾用于开发，也没有扫描噪点，因此实际扫描 PDF 的错误可能更多。

| 错误 | 数量 |
|---|---|
| 一个字被切开，分在两行 | 8 处（0.49%） |
| 句号或右括号出现在行首，或左括号出现在行尾 | 10 处（0.61%） |

在 Apple M2 Mac 上使用 GPU 转换一份 350 页的扫描 PDF，用时约 6 分 30 秒。

## 开发

```sh
git clone https://github.com/Sebansios/cjkpdfopt
cd cjkpdfopt
pip install -e '.[dev]'
python -m pytest
```

如需用自己的 PDF 批量测试，请将 PDF 放入 `corpus/dev/` 文件夹，然后运行 `python scripts/run_suite.py dev`。文件名须以 `ko_`、`ja_`、`zh_` 或 `en_` 开头。开发所用的文档受著作权保护，未收入本仓库。

## 许可证

本项目采用 [AGPL-3.0](LICENSE) 许可证。所用程序库和模型的许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
