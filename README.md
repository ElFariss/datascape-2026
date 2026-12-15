# Tembok Ratapan Solo — DATASCAPE 2026 Package Condition Classification

<p align="center">
  <img src="assets/pipeline-overview.gif" alt="DATASCAPE 2026 Pipeline Overview" width="100%">
</p>

## Achievement

<p align="center">
  <img src="assets/penghargaan-datascape-1.png" alt="Sertifikat Penghargaan Juara 1 DATASCAPE 2026 Data Mining - Muhammad Faris El Hakim (Tembok Ratapan Solo, Universitas Brawijaya)" width="32%">
  <img src="assets/penghargaan-datascape-2.png" alt="Sertifikat Penghargaan Juara 1 DATASCAPE 2026 Data Mining - Taqiyudin Miftah Adn (Tembok Ratapan Solo, Universitas Brawijaya)" width="32%">
  <img src="assets/penghargaan-datascape-3.png" alt="Sertifikat Penghargaan Juara 1 DATASCAPE 2026 Data Mining - Aditya Akbar (Tembok Ratapan Solo, Universitas Brawijaya)" width="32%">
</p>

**Tembok Ratapan Solo won first place in the Data Mining branch of DATASCAPE 2026.** The award and team affiliation are shown in the award certificates above.

## Project at a Glance

This project classifies package photos into **Aman**, **Rusak**, and **Lainnya**. The notebook brings together image quality checks, visual deduplication, two documented training-label routes, adaptive preprocessing, a dual-backbone image classifier, five-fold out-of-fold evaluation, and an RBF score correction.

The classifier combines pretrained DINOv3 ConvNeXt-Small and ViT-B/16 features. LoRA adapts the final blocks of both backbones, and a small fusion head produces the three class scores. Image-specific preprocessing applies denoising, contrast enhancement, or sharpening only when training-derived image quality checks meet the corresponding gates.

The repository includes the report notebook, the project images, and reproduction instructions. It does **not** include competition photos, calibration CSVs, pretrained weights, or saved training checkpoints. The RBF calibration targets are historical submission predictions, not official test labels; see [Reproducibility](REPRODUCIBILITY.md) and the limitations below before interpreting the reported results.

## Classification Task

Each input is a package photograph assigned one of three labels:

| Label | Meaning in this project |
| --- | --- |
| **Aman** | A package or box that appears intact and suitable for shipping. |
| **Rusak** | A package or box with visible dents, tears, water damage, or crushing. |
| **Lainnya** | Nonstandard packaging such as food packaging, shopping bags, or paper bags. |

The notebook treats these as the three supervised classes in the supplied dataset. It does not implement an open-set detector for every object or package type not seen during training.

## Dual-Backbone DINOv3 Feature Fusion

![Dual-backbone DINOv3 feature fusion architecture](assets/dual-backbone-feature-fusion.png)

The diagram summarizes the classifier head and two feature branches used by the notebook.

1. **Visual deduplication.** CLIP image embeddings identify connected components using a cosine-similarity threshold of 0.93. One representative is selected from each component, reducing the training set from 12,224 images to 7,830. Because the components are transitive, every pair of images in a component is not guaranteed to be above the threshold.
2. **Two training-label routes.** The notebook applies inline mappings A and B to the retained images. The mappings disagree on 268 images. They use the same retained photos, folds, preprocessing, architecture, and training setup; they are alternative label mappings, not independent annotators or model-architecture ablations.
3. **Adaptive image preprocessing.** OpenCV measures image characteristics using thresholds derived from retained training data. The selected operations are colored non-local means denoising for grain, CLAHE on luminance for eligible dark images, and light unsharp masking for eligible blur. When multiple operations apply, the notebook uses denoising, CLAHE, then sharpening. The same gates are used for train, validation, and test images.
4. **Feature extraction and adaptation.** The ConvNeXt-Small and ViT-B/16 branches use pinned DINOv3 model revisions. LoRA is applied to linear modules in the last two blocks of each branch (rank 8, alpha 16, dropout 0.05). The pooled features are normalized, concatenated, and sent through a 512-unit GELU/dropout head to three logits.
5. **Validation and inference.** Each label route uses five folds, with out-of-fold predictions and per-class error analysis. Test predictions combine fold outputs with test-time augmentation. A radial basis function (RBF) correction then adjusts the scores using six historical-submission CSV partitions for that route.

The notebook also reports CLIP embedding analysis, label-transition checks, image-quality and train/test diagnostics, confusion matrices, reliability plots, selected Captum LayerGradCAM examples, and a deployment design. The deployment diagram is a proposal; the notebook does not deploy an online service.

## Development Results and Their Limits

The notebook records these five-fold out-of-fold macro-F1 results against the mapped training labels:

| Label route | OOF macro-F1 |
| --- | ---: |
| A | 0.91326 |
| B | 0.90860 |

These scores describe predictions on retained training images held out by fold and evaluated against the corresponding A or B mapping. They are not scores against a newly collected gold-label set.

The six calibration CSVs per route partition historical predictions for the test filenames. Those predictions are used as pseudo-label targets by the RBF correction, and also informed some candidate training-label changes. They are not official test ground truth. Therefore, matching the historical archive or exporting a competition submission does not establish hidden-test accuracy or leaderboard performance. The notebook contains no independently labeled test evaluation.

Other limits include the manually reviewed examples covering only a subset of images, possible false merges or missed near-duplicates, subjective label boundaries, and the absence of ablations that isolate the contribution of each backbone or LoRA. Training is seeded and model revisions are recorded, but bit-for-bit repeatability across hardware and library builds is not guaranteed.

## Repository Contents

| Path | Description |
| --- | --- |
| [notebook/Tembok Ratapan Solo_Notebook_Datascape.ipynb](notebook/Tembok%20Ratapan%20Solo_Notebook_Datascape.ipynb) | Indonesian technical report, data audit, full training workflow, validation, and calibrated prediction export. |
| [assets/](assets/) | The DATASCAPE achievement certificates and supplied dual-backbone architecture illustration. |
| [datasets/](datasets/) | Empty local-only location for the input package; private data and generated outputs are ignored by Git. |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Input contract, environment setup, model access, and run instructions. |
| [requirements.txt](requirements.txt) | Python dependencies; the PyTorch and TorchVision CUDA build matches the recorded notebook runtime. |

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the exact input tree and execution steps.
