# ROAM-PPG: domain generalization and test-time adaptation for contactless PPG synthesis

Code for the article "ROAM-PPG: Physics-Informed Domain Generalization and Test-Time Adaptation for Contactless
Photoplethysmogram Synthesis under Motion, Range and Hardware Shift in Commodity Wi-Fi Sensing".

All files sit in one folder. Python 3.10 or later; see `requirements.txt`.

## Data

The physiology comes from the BIDMC PPG and Respiration dataset on PhysioNet
(https://physionet.org/content/bidmc/1.0.0/). Download the release and set `BIDMC_DIR` to it. The ten-domain radio
benchmark is generated from these recordings; no radio data are shipped.

## Files

| File | Purpose |
|---|---|
| `radio_sim.py` | Shared constants, BIDMC loading, R-peak and PPG-foot detection (from the earlier benchmarks) |
| `roam_sim.py` | Ten sensing domains: geometry (range, chest orientation), posture, motion levels, rooms, two-antenna channel, laboratory SDR and commodity chipset impairments, CSI-ratio sanitisation |
| `build_roam.py` | Renders the benchmark for all subjects (`$CS_WORKDIR/.cache/roam/`) |
| `roam_front.py` | Input front ends (CSI residual, motion-separation macro channels, phase-domain ablation) and the reflection-geometry augmentation |
| `roam_models.py` | Synthesis network with batch normalisation; MixStyle |
| `roam_train.py` | Folds, protocols (LAB, LOCO-R/P/M/H, MD), training of all methods, adaptation modes and the periodicity-consistency safeguard |
| `roam_tta_eval.py` | Test-time adaptation stage on the trained models |
| `roam_metrics.py` | Window metrics: correlation, heart-rate error, usable HR and IBI windows |
| `roam_analyse.py` | Window table, respiration-lock diagnostics, model-free reference, window context |
| `roam_summary.py` | Subject-level aggregation, Wilcoxon/Holm statistics, motion breakdown -> `results/roam_summary.json` |
| `roam_cost.py` | Parameters, multiply-accumulates, CPU latency |
| `roam_extra.py` | Per-fold results, heart-rate agreement (Bland–Altman), usable windows by context, subject-level adaptation gain |
| `roam_figs.py`, `fig_arch4.py` | Figures (grayscale) |

## Reproduce

```
export BIDMC_DIR=/path/to/bidmc-ppg-and-respiration-dataset-1.0.0
export CS_WORKDIR=$PWD
python build_roam.py                         # benchmark, about 4 min on 2 cores
ROAM_NO_TTA=1 python roam_train.py 0         # all protocols and methods for fold 0 (repeat for folds 1 and 2)
python roam_tta_eval.py 0 1                  # adaptation modes on the trained models
python roam_analyse.py && python roam_summary.py && python roam_cost.py
python roam_figs.py results/figures && python roam_extra.py results/figures
```

Each configuration writes `<protocol>_<method>_f<fold>.npz` (test predictions for every adaptation mode) and the
trained weights `.pt`; reruns skip finished configurations.

## Licence

MIT, see `LICENSE`.
