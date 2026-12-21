# Koe re-ID model (cow re-identification)

An ONNX embedding model that recognises individual dairy cows from a picture of the cow.
It returns a fingerprint per picture (512 or 768 numbers, see below); compare fingerprints with cosine similarity
(after L2-normalising) to find the same cow again.

**Download:** see [Releases](../../releases).

| version | file | size | licence | notes |
|---|---|---|---|---|
| **v6** (2026-12-21) | `koe_reid_v6_336_cls768_b1_lb127.onnx` | 328 MB | **CC BY-NC-SA 4.0** (non-commercial) | **336×336 input**, about 2× the compute of v5; better on unseen herds, night-IR and unmasked crops |
| v5 (2026-12-15) | `koe_reid_v5_cls768_b1_lb127.onnx` | 327 MB | **CC BY-NC-SA 4.0** (non-commercial) | better open-set and night-IR results; trained partly on non-commercial datasets |
| v3 (2026-12-05) | `koe_reid_v3_b1_lb127.onnx` | 345 MB | CC BY 4.0 | also for commercial use |

## Use in AI Detector / CowCatcher

Put the download link of the `.onnx` file in the individuals (recognition) model field.
Everything the app needs is in the model's metadata, so no manual settings are required:

| metadata key | value | meaning |
|---|---|---|
| `letterbox` | `127` | keep proportions, centre on grey 127 (do **not** stretch) |
| `mean` | `0.485,0.456,0.406` | normalisation (ImageNet) |
| `std` | `0.229,0.224,0.225` | normalisation (ImageNet) |

## Details (all versions)

- Input `images`: float32 RGB, 1×3×224×224 for v3 and v5, **1×3×336×336 for v6** (fixed batch 1), pixels /255 then `(x - mean) / std`.
- Pre-processing as trained: cow crop with everything outside the cow outline set to grey 127,
  then letterboxed to the input size on grey 127 (INTER_AREA when shrinking, INTER_CUBIC when enlarging).
- Output `emb`: v3 1×512; v5 1×768; v6 1×768. Embeddings of different versions cannot be compared with each other.
- The models contain no photos, names or animal numbers.

### v6

- Replaced on 2026-12-21: the first v6 file (output 512, with the Linear + BatchNorm1d head) was swapped for this one,
  which outputs the 768-d CLS token of the backbone (head left out at export, like v5). Same weights (run 2, epoch 8, EMA).
  The 512-d head lost much of the gain on unseen herds; without it v6 is clearly better.
- Architecture: DINOv2-B (`vit_base_patch14_dinov2`) at 336×336, trained with a Linear 768→512 + BatchNorm1d head and
  Sub-center ArcFace (K=3), layer-wise LR decay, EMA weights and batches of one farm at a time. Last 6 blocks fine-tuned.
- Night-IR (grey) pictures: same pre-processing hint as v5 (metadata key `ir`).
- Training data: 605 identities. Barn-camera pictures of two Dutch dairy farms (132 cows) plus SideViewCows2026,
  MultiCamCows2024, OpenCows2020, BECA-L, CoBRA, MmCows and Holstein2025.
- Never used for training: holstein-thermal (Groningen), ETH tracks and Cows2021.
- Results, Rec@99 with the AI Detector open-set protocol (40 % strangers), both models as 768-d CLS output:

  | benchmark | v5 | **v6** |
  |---|---|---|
  | c2 day (masked) | **88.6 %** | 80.0 % |
  | c2 day (unmasked) | – | **91.6 %** |
  | c3 night-IR (masked) | 56.2 % | **63.7 %** |
  | ETH unseen (masked) | 40.3 % | **44.2 %** |
  | ETH unseen, night | **23.8 %** | 22.7 % |
  | ETH unseen (unmasked) | 24.9 % | **39.5 %** |
  | holstein-thermal (383 cows) | 41.3 % | **51.6 %** |
  | Cows2021 top-down (unseen) | 66.6 % | **69.7 %** |

  Rec@99 = share of known cows named correctly when the threshold is set so 99 % of the given names are right.
  The epoch was picked on holstein-thermal (with the 512-d head); ETH and Cows2021 were never used for choosing.
  v6 is weaker than v5 on masked day pictures of the c2 barn.
- SHA-256: `2ae553fa056d76066455b24ed3e5054b53e170c398a29afe0f6ae44567cab96d`

### v5

- Architecture: DINOv2-B (`vit_base_patch14_dinov2`), trained with a Linear 768→512 + BatchNorm1d head and
  Sub-center ArcFace (K=3), layer-wise LR decay, EMA weights and domain-balanced batches.
  The released file outputs the 768-d CLS token of the backbone (head left out at export).
- Augmentation includes simulated 850 nm night-IR. For night-IR (grey) images, best results come from
  first brightening the cow: 95th percentile of the cow pixels to ~210, at most 3×, background stays 127
  (metadata key `ir`). Without it the model still works.
- Training data: robot-exit photos from one Dutch dairy farm (67 cows) plus SideViewCows2026, CoBRA,
  OpenCows2020, MultiCamCows2024 and MmCows (335 identities).
- Never used for training: holstein-thermal (Groningen), ETH tracks, Cows2021, and held-out days and
  confirmed heat photos from the own farm. holstein-thermal and ETH are therefore fair external tests.
- Results on the own farm (held-out data):

  | model | heat photos top-1 / top-3 | other-day robot top-1 | open set day (Rec@99) | open set night-IR (Rec@99) |
  |---|---|---|---|---|
  | v3 | 64 / 76 % | 92 % | 67 % | 62 % |
  | **v5** | **73 / 80 %** | 94 % | **89 %** | **97 %** |

  Rec@99 = share of known cows recognised correctly when the threshold is set so only 1 % of unknown
  cows get a name (40 % of the test cows held out as strangers). Night-IR heat photos (only 11) were
  weaker for v5 (55 % vs 64 %). These results were measured with the 512-d head output.
- SHA-256: `5b10ca6f897573bfa1a1ddbccb874179fb542452f62cee32187ae9618a8b68ed`

### v3

- Architecture: DINOv2-B (`vit_base_patch14_dinov2`) + Linear 768→512 + BatchNorm1d, fine-tuned with ArcFace.
- Training data: own robot-exit photos from one Dutch dairy farm plus SideViewCows2026 and CoBRA.
- SHA-256: `f08362ecb02be3b1bd3c1dfb527f25a9e699b0432dd71fb46d92ef1ee4217cbc`

## Licence and attribution

**v3** is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
free to use and share, including commercially, with attribution.

**v5** and **v6** are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):
non-commercial use only, with attribution, and adaptations under the same licence, because they were
trained partly on datasets with non-commercial terms.

All build on:
- DINOv2 (Meta AI), Apache-2.0.
- SideViewCows2026, doi [10.5281/zenodo.21605650](https://doi.org/10.5281/zenodo.21605650), CC BY 4.0.
- CoBRA re-identification youngstock, doi [10.5281/zenodo.15018518](https://doi.org/10.5281/zenodo.15018518), CC BY 4.0.

v5 and v6 also build on:
- OpenCows2020, University of Bristol, doi [10.5523/bris.10m32xl88x2b61zlkkgz3fml17](https://doi.org/10.5523/bris.10m32xl88x2b61zlkkgz3fml17), Non-Commercial Government Licence.
- MultiCamCows2024, University of Bristol (data.bris `2inu67jru7a6821kkgehxg3cv2`), Non-Commercial Government Licence.
- MmCows, [neis-lab/mmcows](https://huggingface.co/datasets/neis-lab/mmcows), CC BY-NC-SA 4.0.

v6 also builds on:
- BECA (BECA-L part), figshare item 32070171, CC BY 4.0.
- Holstein2025, [JZM-shuimu/Cattle-ID](https://github.com/JZM-shuimu/Cattle-ID). No licence was stated there when it was used.
