# Split Learning Threat-Indexed Evaluation

This repository implements the experimental pipeline behind the split-learning study of the paper "Transcript-Level Privacy Metrics and
Objective-Aware Split-Point Selection in Plain
Split Learning".

The codebase is centered on the Step 2 to Step 8 workflow:

1. train split models and dump transcripts
2. compute cut selectors
3. run passive attacks
4. build the metric layer
5. evaluate selector usefulness
6. summarize the study outputs

It supports:

- real `cifar10`, `cifar100`, `tiny_imagenet`, and `breast_cancer`
- plain-SL and auxiliary tracks
- dense image cut coverage
- label-side selectors from the updated paper
- Docker-first execution for reproducible runs

## Repository Layout

- `src/sl_exp/`: implementation
- `configs/`: experiment manifests
- `data/`: dataset cache / extracted datasets
- `outputs/`: run artifacts, progress files, summaries
- `Dockerfile`, `Makefile`: reproducible execution entrypoints

## Docker Image

Build the image:

```bash
make docker-build IMAGE_NAME=sl-exp
```

Validate the main manifest:

```bash
make docker-validate IMAGE_NAME=sl-exp
```

Open a shell in the image:

```bash
make docker-shell IMAGE_NAME=sl-exp
```

## Data Setup

The project defaults to real datasets with `SL_DATA_MODE=real`.

- `cifar10` and `cifar100` are downloaded automatically into `SL_DATA_ROOT` (default: `data/`)
- `breast_cancer` uses the real sklearn dataset automatically
- `tiny_imagenet` must exist as an extracted `tiny-imagenet-200/` directory and can be pointed to with `SL_TINY_IMAGENET_ROOT`

### Automatic datasets

Nothing needs to be downloaded manually for:

- `cifar10`
- `cifar100`
- `breast_cancer`

The first real-data run will download CIFAR-10 and CIFAR-100 into `data/` automatically.

### Tiny ImageNet download and preprocessing

Tiny ImageNet is the only dataset that must be prepared manually.

1. Download `tiny-imagenet-200.zip` from the Tiny ImageNet release page.
2. Place it under `data/`.
3. Extract it so that this file exists:

```text
data/tiny-imagenet-200/wnids.txt
```

One simple preparation sequence is:

```bash
mkdir -p data
cd data
unzip tiny-imagenet-200.zip
cd ..
```

The loader expects the standard Tiny ImageNet layout:

```text
data/tiny-imagenet-200/
  wnids.txt
  train/<wnid>/images/*.JPEG
  val/images/*.JPEG
  val/val_annotations.txt
```

If your extracted directory lives somewhere else, point the code to it with:

```bash
export SL_TINY_IMAGENET_ROOT=/absolute/path/to/tiny-imagenet-200
```

Inside Docker, the equivalent is:

```bash
export DOCKER_ENV='-e SL_DATA_MODE=real -e SL_DATA_ROOT=/workspace/data -e SL_TINY_IMAGENET_ROOT=/workspace/data/tiny-imagenet-200 -e SL_CPU_THREADS=56 -e SL_DATA_WORKERS=14 -e SL_INTEROP_THREADS=1'
```

If you do not want Tiny ImageNet, simply omit it from `--dataset-ids`.

## Main Commands

Emit the full core-image execution plan:

```bash
make docker-cli IMAGE_NAME=sl-exp ARGS="emit-core-image-plan configs/experiment_matrix.yaml --output outputs/core_image_execution_plan.csv"
```

Run the complete core-image suite:

```bash
make docker-cli IMAGE_NAME=sl-exp DOCKER_ENV="$DOCKER_ENV" ARGS="run-core-image-study configs/experiment_matrix.yaml --output-root outputs/core_image_full --dataset-ids cifar10,cifar100,tiny_imagenet --model-ids resnet20_split,plainnet20_split --seeds 0,1,2 --epochs 120 --checkpoints 5,20,40,80,120 --batch-size 8 --extract-samples 8 --label-extract-samples 128 --label-pool-fraction 0.1 --label-attack-train-samples 64 --label-attack-test-samples 64 --label-attack-primary-metric balanced_accuracy"
```

Run the same suite without Tiny ImageNet:

```bash
make docker-cli IMAGE_NAME=sl-exp DOCKER_ENV="$DOCKER_ENV" ARGS="run-core-image-study configs/experiment_matrix.yaml --output-root outputs/core_image_full_notiny --dataset-ids cifar10,cifar100 --model-ids resnet20_split,plainnet20_split --seeds 0,1,2 --epochs 120 --checkpoints 5,20,40,80,120 --batch-size 8 --extract-samples 8 --label-extract-samples 128 --label-pool-fraction 0.1 --label-attack-train-samples 64 --label-attack-test-samples 64 --label-attack-primary-metric balanced_accuracy"
```

Run the stress sweep:

```bash
make docker-cli IMAGE_NAME=sl-exp DOCKER_ENV="$DOCKER_ENV" ARGS="run-stress-sweep configs/experiment_matrix.yaml --output-root outputs/stress_sweep --dataset-ids cifar10,cifar100 --model-ids resnet20_split,plainnet20_split --seeds 0,1,2 --epochs 120 --checkpoints 5,20,40,80,120 --batch-size 8 --extract-samples 8 --label-extract-samples 128 --label-pool-fraction 0.1"
```

## Reusing Existing Transcripts

If training is already done, rerun only the downstream pipeline:

```bash
make docker-cli IMAGE_NAME=sl-exp DOCKER_ENV="$DOCKER_ENV" ARGS="run-core-image-postprocess configs/experiment_matrix.yaml --output-root outputs/core_image_postprocess --transcript-root outputs/core_image_full/transcripts"
```

For a focused label-only pass:

```bash
make docker-cli IMAGE_NAME=sl-exp DOCKER_ENV="$DOCKER_ENV" ARGS="run-core-image-postprocess configs/experiment_matrix_label_only.yaml --output-root outputs/label_only_postprocess --transcript-root outputs/core_image_full/transcripts --label-attack-train-samples 64 --label-attack-test-samples 64 --label-attack-primary-metric balanced_accuracy"
```

## Progress Tracking

Every core-image run writes live progress files under:

```text
<output-root>/progress/
```

The main ones are:

- `progress_latest.json`: current stage, percent complete, ETA
- `progress_events.csv`: full progress event stream
- `progress.svg`: quick visual progress plot

Example:

```bash
cat outputs/core_image_full/progress/progress_latest.json
tail -f outputs/core_image_full.run.log
```

## Important Runtime Knobs

- `SL_DATA_FRACTION`: run on a smaller global fraction such as `0.01`
- `--label-extract-samples`: larger transcript budget for label selectors
- `--label-pool-fraction`: larger source pool for the label-only transcript dump
- `--label-attack-train-samples`, `--label-attack-test-samples`: stratified label-attack budgets
- `--label-attack-primary-metric`: `accuracy`, `balanced_accuracy`, `macro_f1`, or `ovr_auc`

These are especially useful for fast label-side diagnosis before expensive full reruns.

## Expected Outputs

After a successful core-image run, the main outputs are:

- `transcripts/`
- `selectors/`
- `attacks/`
- `metric_layer/`
- `evaluation/`
- `study_summary/`

The most useful final tables usually live in:

- `study_summary/core_image_main_table.csv`
- `study_summary/core_image_best_selector_by_attack.csv`
- `study_summary/core_image_pareto_summary.csv`

## Notes

- The repository is designed for Python 3.11 and is easiest to run through Docker.
- `outputs/` and `data/` are intentionally kept outside the cleanup pass because they contain experiment artifacts and dataset caches.
- If you want a smaller trial before a full run, use `SL_DATA_FRACTION=0.01` or `0.05` and keep the same CLI shape.
