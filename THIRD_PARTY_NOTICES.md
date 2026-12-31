# Third-party notices

None of these are included in this repository. They are installed as dependencies or downloaded on first run.

| Component | Licence | Use |
|---|---|---|
| [PyMuPDF](https://github.com/pymupdf/PyMuPDF) | AGPL-3.0 or Artifex commercial licence | reading and writing PDF |
| [PP-DocLayoutV4 (ONNX)](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx) by PaddlePaddle | Apache-2.0, as tagged on its model page | page layout model, downloaded on first run |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT | running the models |
| [ONNX Runtime WebGPU execution provider](https://pypi.org/project/onnxruntime-ep-webgpu/) | MIT | running the layout model on the GPU |
| [OpenCV](https://github.com/opencv/opencv-python) | Apache-2.0 | image processing |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause and others | arrays |

`marks_h.onnx`, `marks_v.onnx` and `orient.onnx` are small models trained for this project with `scripts/train_marks.py` and `scripts/train_orient.py`, on character images rendered from the fonts installed on macOS. No font files are included.
