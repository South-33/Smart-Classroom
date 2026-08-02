# Active face checkpoints

The Jetson deployment expects local AdaFace checkpoints here. They are large
binary assets and remain ignored by Git; keep their filenames stable and
record any checkpoint switch in the benchmark report that justified it.

The active `cvlface_adaface_ir101_*` exports declare `RGB` input in their
published model configuration. Capture and OpenCV quality code stay in BGR;
the engine converts only at the AdaFace boundary. The `-rgb-v1` suffix in the
persisted embedding backend IDs is intentional: older BGR enrollment stores
must be rebuilt from retained source frames before using the corrected path.
