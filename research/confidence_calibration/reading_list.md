# Reading list - RF-DETR confidence calibration

arXiv IDs as surfaced by the research agents. NOTE: the lean run had no separate adversarial citation-verify pass - spot-check each before relying.

## Calibration (object detectors)
- On Calibration of Object Detectors: Pitfalls, Evaluation and Baselines (ECCV 2024; isotonic > Cal-DETR by >7 D-ECE): https://arxiv.org/abs/2405.20459
- Object-Level Calibration / DETR score over-dispersion: https://arxiv.org/abs/2412.01782

## Conformal / risk control (the threshold guarantee)
- Conformal Risk Control (CRC): https://arxiv.org/abs/2208.02814
- RCPS - Risk-Controlling Prediction Sets: https://arxiv.org/abs/2101.02703
- Learn-then-Test (LTT): https://arxiv.org/abs/2110.01052
- Sequential Conformal Risk Control for detection (SeqCRC, incl. DETR): https://arxiv.org/abs/2505.24038
- Calibrated Selective Classification: https://arxiv.org/abs/2208.12084

## Tooling
- github.com/fiveai/detection_calibration  (ECCV-2024 official; isotonic/Platt, D-ECE/LaECE, IoU matching)
- github.com/EFS-OpenSource/calibration-framework  (netcal; reliability diagrams, box-conditioned calibrators)
- sklearn IsotonicRegression
