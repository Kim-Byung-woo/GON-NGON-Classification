# GON vs. NGON: Cross-attention fusion training

Source code extract accompanying the study *Integrating RNFL and Fundus Photographs for Differentiation of Glaucomatous and Non-Glaucomatous Optic Neuropathy Using Deep Learning*.

## Scope and status

This draft contains the cross-attention training script extracted from the original HTML-exported training notebook. It is not a complete reproduction package. No clinical data, patient identifiers, images, individual predictions, trained weights, or notebook outputs are distributed. Before public release, obtain authorization from the relevant rights holders and verify the licensing and author metadata.

The original architecture, channel conversion, modality-specific transforms, auxiliary loss weights, weighted sampling, class-weighted cross-entropy (label smoothing 0.1), Adam optimizer, and early stopping on fusion validation loss are retained. The internal data path and GPU selection are configurable. Sample image visualization (which also consumed random draws from the training loader), aggregate plots and notebook metadata are omitted. Removing the sample visualization may change the stochastic training trajectory. The original code sets random_state=777 for the inner split but does not establish a global deterministic training seed; identical weights or metrics are not guaranteed.

The script uses the predefined `Fold` column rather than creating patient-level folds. The inner development split follows the original `PID_IDX`-based split. Verify the meaning of `PID_IDX` and patient independence of the original folds against the approved local metadata; this script does not independently validate those properties. Held-out fold evaluation is not performed by this training script.

## Dependencies

The original `histogram_matching.py`, defining `color_adjustment(image, target_mean=...)`, is required and must be supplied separately after review. It was not present in the supplied HTML. Do not substitute a different color-adjustment algorithm if exact study reproduction is intended.

`requirements.txt` lists the manuscript-reported versions for available core dependencies and unpinned dependencies where the exact version is unknown. Python 3.10 and a PyTorch build appropriate for the local CPU/CUDA environment are recommended. The script has been syntax-checked, but has not been run on study data.

## Local input format

Use a CSV with columns `PID_IDX`, `Target`, `Issue`, `Fold`. Target 1 = GON; Target 2 = NGON; Issue 0 = usable; Fold = 0–4. The original training code maps these to class labels 0 and 1 and uses a paired filename pattern such as `0001_1.png` (illustrative, not a real patient identifier).

The local preprocessed image directory must follow the original structure:

```text
<local_data_root>/
  inscribe_rect_fix/RNFL photo/png/
  optic_disc/Fd photo/png/
```

Both modalities must be preprocessed exactly as in the study. The clinical data and fold CSV are not included in this repository.

## Usage

After adding the reviewed original histogram-matching module, installing dependencies and supplying approved local data:

```bash
python train_cross_attention.py --data-dir /path/to/local_data --csv-path /path/to/folds.csv --output-dir outputs --device auto
```

Use a new output directory. Checkpoints are written locally and must not be uploaded without approval.

## Remaining components for a complete study archive

Add the reviewed original histogram-matching module, image preprocessing, other model training and inference code, feature-concatenation comparison, held-out/external ensemble inference, statistical analysis, and interpretation code as applicable. Document the final environment and data access restrictions. Do not describe this training-only extract as the complete analysis pipeline.
