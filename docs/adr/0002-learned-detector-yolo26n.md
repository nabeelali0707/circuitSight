# ADR-0002: Learned CPU detector (YOLO26n → ONNX)

**Status:** Accepted (subject to Gate G1)

**Context:** The research reports that Sketch2Feedback's high circuit hallucination rate came mostly from classical-CV false positives, and names learned detectors as the highest-impact improvement. End-to-end VLM detection on schematics performed very poorly in that paper. CGHD provides a large, CC BY 4.0 hand-drawn circuit dataset with boxes. YOLO26n is a nano model with fast CPU inference (reported up to 43% faster than YOLO11n on CPU).

**Decision:**
- Fine-tune YOLO26n on a reduced CGHD class set, on CPU (overnight).
- Export it to ONNX and run inference with ONNX Runtime CPU.
- Fallbacks are decided at G1: a hybrid (YOLO proposals + VLM crop classification), then VLM tiled detection.

**Consequences:**
- (+) Zero GPU, cheap inference, offline-capable, measurable mAP.
- (−) CPU training is slow; plan overnight runs.
- (−) **Licence:** Ultralytics code is AGPL-3.0. This is fine for the FYP. For commercial distribution, evaluate the Ultralytics enterprise licence or replace the detector with an Apache/MIT-licensed alternative. ONNX export makes swapping easier, but the licence must be checked with care, including whether it applies to the exported weights.
- (−) Domain shift: CGHD drawers vs Pakistani students. This is measured on D-PILOT.
