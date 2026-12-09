# Koe re-ID model (cow re-identification)

An ONNX embedding model that recognises individual dairy cows from a picture of the cow.
It returns a 512-number fingerprint per picture; compare fingerprints with cosine similarity
(after L2-normalising) to find the same cow again.

**Download:** see [Releases](../../releases/latest) → `koe_reid_v3_b1_lb127.onnx` (345 MB).

## Use in AI Detector / CowCatcher

Put the download link of the `.onnx` file in the individuals (recognition) model field.
Everything the app needs is in the model's metadata, so no manual settings are required:

| metadata key | value | meaning |
|---|---|---|
| `letterbox` | `127` | keep proportions, centre on grey 127 (do **not** stretch) |
| `mean` | `0.485,0.456,0.406` | normalisation (ImageNet) |
| `std` | `0.229,0.224,0.225` | normalisation (ImageNet) |

## Details

- Input `images`: float32 RGB, 1×3×224×224 (fixed batch 1), pixels /255 then `(x - mean) / std`.
- Pre-processing as trained: cow crop with everything outside the cow outline set to grey 127,
  then letterboxed to 224×224 on grey 127.
- Output `emb`: 1×512.
- Architecture: DINOv2-B (`vit_base_patch14_dinov2`) + Linear 768→512 + BatchNorm1d,
  fine-tuned with ArcFace.
- Training data: own robot-exit photos from one Dutch dairy farm plus the open datasets below.
  The model contains no photos, names or animal numbers.
- Version: v3 (2026-12-05). SHA-256 of the file:
  `f08362ecb02be3b1bd3c1dfb527f25a9e699b0432dd71fb46d92ef1ee4217cbc`

## Licence and attribution

The model is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
free to use and share, including commercially, with attribution.

It builds on:
- DINOv2 (Meta AI), Apache-2.0.
- SideViewCows2026, doi [10.5281/zenodo.21605650](https://doi.org/10.5281/zenodo.21605650), CC BY 4.0.
- CoBRA re-identification youngstock, doi [10.5281/zenodo.15018518](https://doi.org/10.5281/zenodo.15018518), CC BY 4.0.
