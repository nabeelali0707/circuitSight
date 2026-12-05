# ADR-0010: Detector training may run on a free Google Colab T4 GPU

**Status:** Proposed

**Context:** CLAUDE.md says the system "must run with zero GPUs", and docs/05 §2.2 says to train YOLO26n on CPU overnight and "Do not plan on a GPU". On a laptop CPU, fine-tuning YOLO26n on CGHD for 60–100 epochs takes many hours per run. That leaves little room before Gate G1 (Day 7: mAP@0.5 ≥ 0.60 on the v1 classes excluding `other`, and LED/diode recall ≥ 0.75) to try an image size of 800 or a second class map. A free Colab T4 session trains the same model in a fraction of the time. The zero-GPU rule exists so the product runs cheaply on CPU. Training is a one-off offline step and is not part of the product.

**Decision:**
- Training **may** run on a free Colab T4 GPU (`training/colab_train.ipynb`, `training/train.py --device cuda`).
- **Inference stays CPU-only:** the model is exported to ONNX (`training/export_onnx.py`) and served with ONNX Runtime CPUExecutionProvider (`app/perception/detect.py`). No API or runtime code may require a GPU.
- **The CPU training path stays** as the fallback (`training/train.py --device cpu`, same settings), so the project never depends on Colab being available.
- `training/verify_onnx.py` must pass on a local CPU before a Colab-trained model is used: ONNX-on-CPU detections must match the Colab PyTorch predictions within tolerance.

**Privacy (CLAUDE.md rule 7):** only the **public CGHD dataset** (CC BY 4.0) may be uploaded to Colab or Google Drive. Never upload student photos, drawer photos, pilot photos, or anything under `eval/datasets/`. `training/convert_cghd.py` reads only the CGHD folder it is given, and the zip it writes contains only CGHD images and labels. The notebook holds no API keys, tokens or personal data, and is committed with cleared outputs.

**Consequences:**
- (+) Much faster training iterations before G1; the image-size and class-map experiments become affordable.
- (−) **Free-tier limits:** sessions disconnect when idle or after a time cap, and a GPU is not guaranteed. Mitigation: checkpoints go to Google Drive (`--project` on Drive, `save_period`), and `--resume` continues from `last.pt`. If no GPU is assigned, use the CPU path; do not train on the Colab CPU.
- (−) **Version drift:** Colab's preinstalled torch/CUDA change without notice. Mitigation: the notebook pins `ultralytics` and `albumentations` to the versions in `uv.lock` and prints the torch, CUDA and ultralytics versions next to the metrics.
- (−) **Reproducibility:** GPU training is not bit-for-bit deterministic even with a fixed seed. Mitigation: seed from `config/seeds.yaml`, `deterministic=True`, the converted dataset zip's SHA-256 and the exported ONNX SHA-256 are printed and recorded, and the ONNX hash goes into `versions` at inference. The released artifact is the ONNX file plus its hash, not the training run.
- (−) Google account and Drive access are the user's own; the notebook never automates OAuth consent.
- Licence unchanged from ADR-0002: Ultralytics (AGPL-3.0) lives only in the separate `train` dependency group, never in the API's runtime dependencies.

**Alternatives considered:** CPU-only training (kept as the fallback); paid cloud GPUs (cost, and more account setup); skipping fine-tuning and using the hybrid/VLM fallbacks directly (those are the G1 fallbacks, not a first choice).
