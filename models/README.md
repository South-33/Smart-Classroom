# Model drawers

- `person/` contains active YOLO detector and pose weights used by the engine.
- `face/` contains active AdaFace checkpoints. Enrollment embeddings must be
  regenerated when the selected checkpoint changes.
- `archive/` contains retired local weights kept only for reproducible
  comparison; production configuration must not point there.

TensorRT engines are generated on the Jetson and are intentionally not stored
in this repository.
