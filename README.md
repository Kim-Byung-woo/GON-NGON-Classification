# GON vs. NGON: Cross-attention fusion training

Source code accompanying the study *Integrating RNFL and Fundus Photographs for Differentiation of Glaucomatous and Non-Glaucomatous Optic Neuropathy Using Deep Learning*.

## Overview

This repository contains the implementation and training code for a cross-attention fusion model integrating red-free retinal nerve fiber layer (RNFL) and fundus photographs to differentiate glaucomatous optic neuropathy (GON) from non-glaucomatous optic neuropathy (NGON).

The implementation includes modality-specific backbone networks (DenseNet121 and ResNet34), cross-attention fusion, auxiliary classifiers, histogram matching, weighted sampling, and patient-level cross-validation using predefined fold assignments.

The original model architecture, modality-specific transforms, auxiliary loss weights, class-weighted cross-entropy with label smoothing, Adam optimizer, and early stopping strategy are retained.

## Repository structure

- `train_cross_attention.py`: Cross-attention fusion model implementation and training pipeline.
- `histogram_matching.py`: Histogram matching and color adjustment.
- `requirements.txt`: Required Python packages and dependencies.

## Dependencies

Python 3.10 and a PyTorch build compatible with the local CPU/CUDA environment are recommended.

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

## Local input format

The training script requires a CSV file containing the following columns:

| Column | Description |
|---|---|
| PID_IDX | Image-pair identifier |
| Target | 1 = GON, 2 = NGON |
| Issue | 0 = usable |
| Fold | Predefined cross-validation fold (0–4) |

The training script maps the target values to class labels 0 and 1.

The local preprocessed image directory should follow the structure below:

```text
<local_data_root>/
  inscribe_rect_fix/RNFL photo/png/
  optic_disc/Fd photo/png/
```

Both imaging modalities must be preprocessed according to the procedures described in the manuscript.

## Usage

After installing the required dependencies and preparing the local input data, run:

```bash
python train_cross_attention.py --data-dir /path/to/local_data --csv-path /path/to/folds.csv --output-dir outputs --device auto
```

Model checkpoints are saved in the specified output directory.

## Reproducibility

The training script uses predefined fold assignments and an inner development split based on `PID_IDX`. Users must ensure patient-level independence when preparing their own datasets.

Sample image visualizations and notebook outputs have been omitted from the public implementation. These modifications may affect the stochastic training trajectory. Identical model weights and performance metrics are therefore not guaranteed.

## Data availability and limitations

Clinical data, patient identifiers, medical images, individual predictions, and trained model weights are not distributed through this repository.

This repository provides the cross-attention model implementation, training code, and histogram-matching module. It does not include the complete image preprocessing, external evaluation, or statistical analysis pipeline.
