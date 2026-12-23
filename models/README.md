# models/

Model files are **not stored in this repository**. `python scripts/setup.py` (or `python scripts/fetch_models.py`)
downloads each one from its official source and checks it against the pinned size and SHA-256 in
[`configs/model_checksums.json`](../configs/model_checksums.json). A file that does not match is deleted.

| File | Source | Licence | Size | Needed for |
|---|---|---|---|---|
| `falcon/falcon.pt` | [JusperLee/Falcon](https://huggingface.co/JusperLee/Falcon) @ `e50af934` | Apache-2.0 | 47.2 MB | core |
| `mediapipe/face_landmarker.task` | [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) float16 v1 | Apache-2.0 | 3.8 MB | core |
| `yunet/face_detection_yunet_2023mar.onnx` | [opencv_zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT | 0.23 MB | core |
| `wespeaker_resnet34_lm/voxceleb_resnet34_LM.onnx` | [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) @ `f0c48c29` | CC BY 4.0 | 26.5 MB | `--all`: voice identity checks |
| `tiger_tiny/model.safetensors` + `config.json` | [JusperLee/TIGER-speech-tiny](https://huggingface.co/JusperLee/TIGER-speech-tiny) @ `63c431b0` | Apache-2.0 | 0.49 MB | `--all`: audio-only baseline |
| `deepfilternet3/deep-filter` | [DeepFilterNet v0.5.6 release](https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6) (macOS arm64 binary) | MIT OR Apache-2.0 | 27.9 MB | `--all`: noise suppression (macOS arm64 only) |
| `mediapipe/selfie_multiclass_256x256.tflite` | [MediaPipe image segmenter](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) | Apache-2.0 | 16.4 MB | `fetch_models.py --experiments`: composite generator only |

Core total: 51,147,528 bytes (51.1 MB). Whisper small for the optional transcripts is not downloaded by
setup; faster-whisper fetches it from Hugging Face the first time you ask for a transcript.

Check what is on disk: `python scripts/fetch_models.py --verify`.
