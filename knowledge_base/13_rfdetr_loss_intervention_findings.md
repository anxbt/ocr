# 13 - RF-DETR loss/sampler intervention - findings & verdict (2026-06-08)

Investigated: can **RFS (repeat-factor sampling) + focal-style matcher cost** lift rare-class AP on RF-DETR, kwargs-only (no fork)? Verdict: **NO useful cheap path; stopped.** All points [verified] against installed `rfdetr` (introspected) + a 1-epoch smoke run (`rfdetr_m_vfcc_smoke`).

## What we found
1. **The active classification loss is IA-BCE, not focal.** The run's resolved `training_config.json` shows `ia_bce_loss: true`, `cls_loss_coef: 1.0` - i.e. IoU-aware BCE (the LW-DETR loss), already an **imbalance-aware** loss. The `sigmoid_focal_loss` / `sigmoid_varifocal_loss` / focal matcher code in `rfdetr.models.criterion` & `matcher` (defaults `focal_alpha=0.25`, `set_cost_class=2.0`, `gamma=2` hardcoded) is a **non-default code path** the Lightning trainer does not use via train kwargs.
2. **`RFDETR.__init__` and `.train` are `(self, **kwargs)` - unknown kwargs are SILENTLY IGNORED.** Passing `use_varifocal_loss=True`, `set_cost_class=3.0`, `focal_alpha=...` had **no effect**: none appear in the resolved `training_config.json`, and post-train introspection returned `{}`. Confirmed by the smoke. So "add focal alpha=0.25/gamma=2" is a no-op twice (focal isn't active; kwargs ignored).
3. **Only config-visible loss knob: `cls_loss_coef`** (classification-loss weight, default 1.0) and the `ia_bce_loss` toggle. `set_cost_class` (matcher cost) from the defaults dataclass did NOT surface in the resolved config (Lightning path likely uses other names).
4. **RFS sampler is NOT exposed.** The sampler/dataloader are built inside `rfdetr/training/module_data.py::train_dataloader()` (RandomSampler / `shuffle=True`). Adding RFS = fork/patch that method (multi-hour to ~1 day). RF-DETR also already swaps to a "uniform sampler" for small datasets - more to fight.
5. **The cited "+5-15 AP on rare classes" does NOT transfer.** That's from LVIS (1000s classes, 100k+ images). Our regime is 6 classes, ~1.5k images, **absolute** scarcity (`unclear` = 117 boxes, 0% recall). RFS amplifies existing signal; it cannot create it. `unclear` at 0% looks intrinsically unlearnable, not merely rare.

## Verdict
Loss/sampler tinkering on RF-DETR here is **low-ROI**. The loss is already imbalance-aware; the bottleneck is data, not the loss. **Real levers: (a) more rare-class labels, (b) drop `unclear` as a detector class.** Decision (2026-06-08): stopped experiments.

## Cost note [verified - smoke]
1 epoch @768 + overhead = **3m38s**; a 150-epoch @768 run ~ **~4-7 hr ~ $3-6 on L4** (revises the earlier $6-10 estimate down). The 1-epoch smoke cost only the spin-up + one epoch.

## Provenance
Installed `rfdetr` (version attr unreadable, reported "?"); introspection via `modal_train.py::inspect_rfdetr`; smoke via `modal_train.py::train_rfdetr_lossvariant` (tag `vfcc_smoke`), Modal app run 2026-06-08. Throwaway smoke artifacts live at volume `/runs/rfdetr/rfdetr_m_vfcc_smoke` (safe to delete).
