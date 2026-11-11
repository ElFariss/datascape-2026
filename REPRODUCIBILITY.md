# Reproducibility

## What is and is not included

The repository contains the notebook and its rendered report content. Competition images, the sample submission, the 12 historical-submission calibration CSVs, downloaded pretrained weights, and saved training checkpoints are not included. Place authorized input files locally under `datasets/`; Git ignores everything there except its placeholder file.

A cold run builds the CLIP embeddings, performs the data audit and deduplication, trains both five-fold label routes, fits the RBF correction, and writes predictions and report artifacts. This is a GPU training workflow, not a lightweight inference-only notebook. With `RESUME=True`, the notebook can reuse its own generated artifacts when the recorded signatures and checksums match.

## Required local input package

Create this directory tree under the repository's `datasets/` directory:

~~~text
datasets/DATASCAPE2026_SUBMISSION_PACKAGE/
├── package_manifest.json
├── data/
│   ├── Train_Set/
│   │   ├── Aman/
│   │   ├── Rusak/
│   │   └── Lainnya/
│   ├── Test_Set/
│   └── sample_submission.csv
└── calibration_inputs/
    ├── A/
    │   ├── submission_last2_visual_5.csv
    │   ├── submission_15.csv
    │   ├── submission (15).csv
    │   ├── submission_novel_4_konsistensi_foto.csv
    │   ├── submission_14.csv
    │   └── submission_13.csv
    └── B/
        └── [the same six filenames]
~~~

The train folders must contain the complete original training image set so that deduplication can run before training. The test folder must contain the filenames referenced by `sample_submission.csv`. The sample submission and each calibration CSV must have exactly the columns `filename,label`; filenames must be unique. For each route, the six calibration files must be disjoint and together cover exactly the test filenames. Labels must be `Aman`, `Rusak`, or `Lainnya`.

The notebook currently checks for a `package_manifest.json` file as a package marker; the file contents are not read. Do not add private data or credentials to this repository. For the required historical predictions and official dataset, follow the competition's access and sharing terms.

## Environment

Use Python 3.11. The saved notebook runtime reports PyTorch 2.14.1 with CUDA 13.0. The dependency file pins the matching PyTorch and TorchVision builds; the remaining packages are listed as direct dependencies because their exact versions were not captured in the notebook output. For a fully frozen environment, save the resolved versions from the validated machine with `python -m pip freeze --all` and retain that output with the run artifacts.

The notebook needs a CUDA-capable GPU with enough memory for both pretrained backbones, training, and five-fold inference. The report does not record a minimum GPU memory requirement. CPU-only execution is not a practical substitute for the full training run.

Install the dependencies from the repository root:

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

The PyTorch and TorchVision CUDA 13.0 wheel pairing follows the [official PyTorch previous-version installation instructions](https://pytorch.org/get-started/previous-versions/). Select an appropriate PyTorch wheel index if your GPU runtime requires a different CUDA build, and keep both package versions aligned.

The notebook downloads pretrained models from Hugging Face. Authenticate outside the repository using an account with access to the model repositories; if using `HF_TOKEN`, provide it through the environment or your secret manager and never commit it. The model IDs and revisions are pinned inline in the notebook:

| Model | Revision |
| --- | --- |
| `facebook/dinov3-convnext-small-pretrain-lvd1689m` | `421020015aa4266363db803b6049a529999afb1e` |
| `facebook/dinov3-vitb16-pretrain-lvd1689m` | `5931719e67bbdb9737e363e781fb0c67687896bc` |
| `openai/clip-vit-large-patch14-336` | `ce19dc912ca5cd21c8a653c79e251e808ccabcd1` |

## Run the notebook

Run Jupyter with the package directory as its working directory. The notebook searches the current directory and its parents for the package marker and required input folders.

~~~sh
cd datasets/DATASCAPE2026_SUBMISSION_PACKAGE
jupyter lab "../../notebook/Tembok Ratapan Solo_Notebook_Datascape.ipynb"
~~~

Run cells from top to bottom. A cold run creates training and embedding artifacts in `standalone_dinov3_fusion_outputs/` and EDA tables/figures in `eda_report/`, both under the package directory. Keep these generated files in place to support a later `RESUME=True` run. Review the notebook's input hashes, runtime manifest, fold metrics, and exported CSV checks before using any output.

## Interpreting and comparing runs

The recorded OOF macro-F1 values (0.91326 for A and 0.90860 for B) use the notebook's mapped training labels. The RBF target is historical submission predictions partitioned across six CSVs per route. Neither source provides independent official test ground truth. Do not report the calibrated match to that archive as test accuracy.

To compare a new run, retain the exact notebook revision, full input package, mapping dictionaries, package contents and hashes, pretrained revisions, fold assignments, runtime manifest, and generated checkpoints. Seeded execution helps consistency; different CUDA drivers, GPU types, or dependency versions can change numerical outputs.
