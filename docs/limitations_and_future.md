# Project Limitations & Future Improvements

## Known Limitations

1. **Controlled Background Bias (TrashNet):** Most TrashNet images feature a single waste item photographed against a relatively uniform white or light-colored background. Complex real-world backgrounds, overlapping items, or low-light smartphone photos can reduce confidence.
2. **Class Imbalance (`trash` class):** With 136 deduplicated images (vs. 574 for `paper`), the `trash` category has the fewest training examples, which can lead to higher misclassification between `trash` and visually similar items like `plastic` or `paper`.
3. **Single-Label Classification:** The current classifier predicts one dominant waste category per image rather than detecting multiple waste objects in the same frame.
4. **Regional Recycling Variability:** Recycling rules vary widely across municipalities (for example, plastic resin codes `#3–#7`, pizza boxes with grease, and curbside glass vs. bottle-bank drop-offs). The app provides general best practices plus explicit local-rule reminders rather than geo-targeted municipal rules.
5. **CPU Inference Latency:** Running PyTorch + Grad-CAM on CPU works smoothly for single-image uploads, though throughput under heavy concurrent load is lower than GPU or ONNX Runtime serving.

## Future Improvements

1. **Dataset Expansion & Domain Randomization:** Combine TrashNet with diverse real-world datasets (e.g., TACO, WaRP, or Waste Pictures) and stronger background/lighting augmentations.
2. **Multi-Object Detection:** Upgrade from single-label image classification to YOLOv8/RT-DETR object detection for bins or cluttered countertops containing multiple items.
3. **ONNX Runtime / INT8 Quantization:** Export the selected `MobileNetV3` model to ONNX Runtime for faster cold starts and lower RAM usage on Render Free tier.
4. **Location-Aware Disposal Rules:** Integrate optional ZIP/postal-code lookup for local Municipal Recovery Facility (MRF) acceptance rules.
5. **Active Learning Feedback Loop:** Allow users to flag misclassified items so verified corrections can improve future retraining cycles.
