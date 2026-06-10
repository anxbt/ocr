# YOLO, Training, and Hosting Research Addendum

**Date:** 2026-06-04  
**Context:** Scribble / crossed-out / large-cut masking model for OCR pre-processing.  
**Question answered:** Why not YOLO? If we train/host RF-DETR or the proposal-classifier method, should we use Vapi.ai, Modal, or something else?

---

## 1. Direct Answer

### 1.1 Why not YOLO?

We **can** use YOLO as a benchmark, but I would not make Ultralytics YOLO the default production path unless we are ready for its license/commercial implications.

For this project, the reasons are:

1. **License/commercial risk is the main blocker.**  
   Ultralytics says AGPL-3.0 is fine only if you are comfortable open-sourcing the entire project, and says an Enterprise license is required for commercial products, proprietary/closed-source software, SaaS/cloud systems using YOLO behind the scenes, and custom-trained/fine-tuned YOLO in proprietary/commercial settings.

2. **RF-DETR gives a cleaner commercial path for this experiment.**  
   RF-DETR’s open-source package and Apache-designated models are listed as Apache 2.0 up to detection Large / Seg Large-ish families, while Plus/XL components have a different PML license. So use RF-DETR-S/M/L first, not XL/2XL, if we want a cleaner low-friction commercial path.

3. **YOLO is fast and valid technically, but not uniquely best for our task.**  
   YOLO11 is easy to train/export and very fast. Ultralytics docs list YOLO11n at 1.5 ms T4 TensorRT and YOLO11x at 11.3 ms T4 TensorRT on 640px COCO eval. But our task is high-res document small-object detection where median target boxes are ~0.2–0.3% of page area. Any detector, YOLO included, needs tiling/slicing or higher-resolution crops. YOLO’s speed advantage can evaporate if we must run many tiles per page.

4. **RF-DETR’s own benchmark table claims better AP than YOLO11 at comparable real-time latency, with Apache 2.0 for RF-DETR N/S/M/L.**  
   Treat vendor benchmark numbers cautiously, but they are directionally relevant enough to justify RF-DETR as the primary prototype and YOLO as a secondary baseline.

**Recommendation:** Run YOLO11s/m only as a quick technical baseline if license is acceptable or if it is purely internal evaluation. For production, prefer RF-DETR-S/M/L or another Apache/MIT-compatible detector unless Legal approves Ultralytics Enterprise.

---

## 2. If We Still Test YOLO, How?

Use it as a baseline, not the committed path:

```bash
# Dataset in YOLO format, class IDs:
# 0 crossed_out
# 1 scribbled_out
# 2 large_cut
# Optional non-mask/debug classes only if not auto-masked.
yolo detect train model=yolo11s.pt data=data.yaml imgsz=1024 epochs=100 batch=8
```

Important setup:

- Train only mask categories as positives: `crossed_out`, `scribbled_out`, `large_cut`.
- Keep `overwritten`, `unclear`, and `valid_answer` as non-mask/hard-negative/review data, not mask classes.
- Use high-res or tiled training/inference; do not rely on plain 640px full-page resize.
- Measure pipeline effect, not just mAP:
  - mask-category recall,
  - false-mask-over-non-mask,
  - Gemini Flash OCR improvement,
  - grading-delta improvement.

Exit criterion for YOLO:

- If YOLO11s/m beats RF-DETR-S/M materially on OCR/grading improvement and Legal clears Enterprise/commercial usage, it can be reconsidered.
- Otherwise, keep it as a benchmark only.

---

## 3. Modal vs Vapi.ai for Training/Hosting

### 3.1 Modal

**Fit:** Good fit for this task.

Modal is serverless AI infrastructure. Their docs say it can run low-latency inference, batch jobs, and train/fine-tune open/custom models on GPUs. Billing is per-second compute; no reservation required.

Current official Modal GPU base prices from pricing page:

| GPU | Price / sec | Approx / hr |
|---|---:|---:|
| T4 | $0.000164 | $0.5904/hr |
| L4 | $0.000222 | $0.7992/hr |
| A10 | $0.000306 | $1.1016/hr |
| L40S | $0.000542 | $1.9512/hr |
| A100 40GB | $0.000583 | $2.0988/hr |
| A100 80GB | $0.000694 | $2.4984/hr |
| H100 | $0.001097 | $3.9492/hr |
| H200 | $0.001261 | $4.5396/hr |
| B200 | $0.001736 | $6.2496/hr |

Other Modal costs/plans:

- CPU physical core: $0.0000131/core/sec.
- Memory: $0.00000222/GiB/sec.
- Volumes: $0.09/GiB/month, with 1 TiB/month free included on pricing page.
- Starter: $0 plan with $30/month free credits, 100 containers, 10 GPU concurrency.
- Team: $250/month + compute, includes $100/month free credits and 50 GPU concurrency.
- Region selection: 1.5–1.75× base prices.
- Non-preemptible execution: 3× base prices.

### 3.2 Vapi.ai

**Fit:** Not a fit for this computer-vision training/hosting task.

Vapi’s official docs describe it as a developer platform for **voice AI agents** that make/receive phone calls. Their architecture combines Speech-to-Text, LLM, and Text-to-Speech. Their pricing is call/chat oriented:

- Calls: $0.05/min Vapi hosting cost, excluding model provider costs.
- SMS/chat: $0.005/message.
- STT/LLM/TTS model provider costs are passed through / at cost, or $0 if using your own API key.
- Build plan includes 10 call concurrency; extra lines are $10/line/month.
- HIPAA add-on: $2,000/month.
- Zero Data Retention add-on: $1,000/month.

This does **not** provide GPU training or hosting for an image detector. At most, Vapi could call a webhook that we host elsewhere, but that would still require Modal/RunPod/AWS/etc. Vapi adds no value to the OCR masking pipeline unless the product later has a voice-agent interface.

**Recommendation:** Do not use Vapi for this model. Use Modal for prototypes and optionally move to dedicated GPU/CPU inference later if volume becomes predictable.

---

## 4. Recommended Training / Hosting Methodology

### 4.1 Prototype phase: Modal

Use Modal for both RF-DETR and the proposal-classifier method because it lets us avoid DevOps and pay only for experiment compute.

#### RF-DETR training

- GPU: Start with **A10** or **L4**.
  - A10: ~$1.10/hr; better for training if memory/throughput matters.
  - L4: ~$0.80/hr; cheaper, good for inference and small training runs.
  - L40S: ~$1.95/hr if A10/L4 is too slow or memory-bound.
- Dataset: COCO or YOLO format; RF-DETR auto-detects common formats per docs.
- Model: RF-DETR-S or RF-DETR-M first; RF-DETR-L only if accuracy gap justifies latency/cost.
- Storage: Modal Volume or external S3/R2/Supabase bucket for dataset/model artifacts.
- Training job shape:
  - convert annotations to canonical dataset,
  - group split by submission key,
  - train full-page + tiled crops,
  - evaluate mask-category recall and false-mask-over-non-mask,
  - write model artifact + metrics JSON.

Rough experiment cost examples using Modal base rates:

| Experiment | GPU | Duration assumption | Cost |
|---|---:|---:|---:|
| sanity RF-DETR-S train | L4 | 2 hr | ~$1.60 |
| main RF-DETR-S/M train | A10 | 4 hr | ~$4.41 |
| heavier RF-DETR-M/L train | L40S | 4 hr | ~$7.80 |
| H100 exploratory run | H100 | 1 hr | ~$3.95 |

These are compute-only estimates and assume base pricing, no region multiplier, no non-preemptible multiplier, and no long storage/network extras.

#### Proposal + classifier training

- GPU: L4 or T4 is probably enough.
- Cache DINOv2 embeddings once; then train logistic regression/MLP cheaply on CPU or small GPU.
- If deploying a small CNN, train/fine-tune MobileNet/EfficientNet on L4/T4.
- Cost should be lower than RF-DETR unless proposal generation is extremely expensive.

### 4.2 Inference phase options

#### Option A — Modal serverless endpoint

Best for: low/medium volume, bursty workloads, early production.

Method:

1. Deploy a Modal web endpoint.
2. Load RF-DETR / ONNX / TensorRT model at container startup.
3. Accept image bytes or S3 path.
4. Run full-page + tiled inference.
5. Return mask JSON + optionally masked image path.

Pros:

- No fixed GPU server while idle.
- Easy to autoscale.
- Fast iteration.

Cons:

- Cold starts matter unless using warm containers / snapshots / min containers.
- Tiled inference can make per-page GPU time non-trivial.
- At high steady volume, a dedicated instance may be cheaper.

#### Option B — Batch inference job on Modal

Best for: grading jobs that can wait seconds/minutes and process many pages at once.

Method:

- When a submission batch arrives, launch Modal batch inference for N pages.
- Pack pages into batches and run tiles efficiently.
- Store masked images / region JSON, then continue OCR.

This is likely the best first production shape because OCR/grading pipelines are often batchy rather than interactive.

#### Option C — CPU deployment after export

Best for: very low marginal cost if latency is acceptable.

Method:

- Export model to ONNX/TensorRT/OpenVINO where possible.
- Run CPU inference in existing backend worker.
- Use GPU only for training and occasional re-training.

This can beat all hosted GPU options if the model is small enough and throughput is low/moderate. Test before committing to GPU serving.

#### Option D — Dedicated GPU instance later

Best for: stable high volume.

If pages are continuously flowing and GPU utilization is high, serverless per-second pricing may become more expensive than a reserved/dedicated GPU instance. Move only after measuring:

- pages/day,
- tiles/page,
- average inference seconds/page,
- cold-start rate,
- GPU utilization,
- cost per 1,000 pages.

---

## 5. Cost Model to Track Internally

Use this unit equation:

```text
cost_per_page = (gpu_seconds_per_page * gpu_price_per_second)
              + (cpu_core_seconds_per_page * cpu_price_per_core_second)
              + (memory_gib_seconds_per_page * memory_price_per_gib_second)
              + storage/network overhead
```

For Modal GPU-only approximation:

```text
cost_per_1000_pages ~= 1000 * gpu_seconds_per_page * gpu_price_per_second
```

Examples:

| GPU | If 0.25 GPU-sec/page | If 1.0 GPU-sec/page | If 3.0 GPU-sec/page |
|---|---:|---:|---:|
| L4 ($0.000222/s) | $0.055 / 1k pages | $0.222 / 1k pages | $0.666 / 1k pages |
| A10 ($0.000306/s) | $0.077 / 1k pages | $0.306 / 1k pages | $0.918 / 1k pages |
| L40S ($0.000542/s) | $0.136 / 1k pages | $0.542 / 1k pages | $1.626 / 1k pages |

Even 3 GPU-sec/page is still under ~$1/1k pages on A10 base pricing, but real costs can rise with cold starts, CPU/memory billing, region multipliers, non-preemptible settings, and inefficient tiling.

Given that Gemini Flash OCR cost and grading accuracy are the real business constraints, this masking model is likely economically viable **if** it materially reduces OCR/grading retries or high-cost escalations.

---

## 6. Final Recommendation

1. **Do not use Vapi.ai** for this CV model. It is a voice AI platform, not GPU model training/hosting infra.
2. **Use Modal for the prototype** because it is fast, cheap, serverless, and supports both training and inference jobs.
3. **Use RF-DETR-S/M/L first** for production-candidate experiments because of license clarity and strong detection/segmentation benchmark position.
4. **Use YOLO11s/m only as a baseline** unless Legal approves Ultralytics Enterprise or you are willing to open-source the full relevant project under AGPL-3.0 obligations.
5. **Measure cost per 1,000 pages**, not just GPU hourly price. The likely deciding metric is whether masking reduces OCR poisoning enough to lower downstream grading error/retry cost.

---

## Sources

- Ultralytics YOLO11 docs: https://docs.ultralytics.com/models/yolo11/  
  Establishes supported tasks, train/export support, and YOLO11 speed/mAP table.
- Ultralytics license page: https://www.ultralytics.com/license  
  Establishes AGPL vs Enterprise requirements for commercial/private/SaaS/custom-trained YOLO usage.
- RF-DETR GitHub/docs: https://github.com/roboflow/rf-detr  
  Establishes RF-DETR architecture, DINOv2 backbone, Apache-designated models, and benchmark table versus YOLO11.
- RF-DETR training docs: https://rfdetr.roboflow.com/learn/train/ and https://rfdetr.roboflow.com/1.5.0/learn/train/dataset-formats/  
  Establish custom dataset training and COCO/YOLO format support.
- Modal docs: https://modal.com/docs/guide and https://modal.com/docs/guide/gpu  
  Establish Modal as serverless AI infra for inference, batch jobs, and training/fine-tuning, with supported GPU types.
- Modal pricing: https://modal.com/pricing  
  Establish current GPU/CPU/memory/storage prices and plan constraints.
- Vapi docs: https://docs.vapi.ai/quickstart/introduction  
  Establish Vapi as a platform for voice AI agents combining STT, LLM, and TTS.
- Vapi pricing: https://vapi.ai/pricing  
  Establish $0.05/min call hosting, $0.005/message, pass-through provider costs, concurrency, and compliance add-on pricing.
