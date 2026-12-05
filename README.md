# vlm-adversarial

Adversarial attacks on, and input-purification defenses for, Qwen
vision-language models (Qwen2-VL / 2.5-VL / 3-VL / 3.5), aimed at document /
OCR question answering.

All attacks optimize the processor's `pixel_values` directly. `eps` and
`eps_step` are always in **pixel space** (e.g. `8/255`), and adversarial
`pixel_values` can be turned back into a real image file.

## Install

```bash
uv venv && uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
uv pip install -e ".[all]"        # extras: qwen, defenses, metrics, dev
```

## Quick start

```python
import vlm_adversarial as va
from vlm_adversarial.metrics import compare_images

model, processor = va.load_qwen("Qwen/Qwen3.5-0.8B")
layout = va.QwenImageLayout.from_processor(processor)
image = va.load_image("images/ocr.png", size=(768, 768))
prompt = "What is the Owner Name? Answer with only the Owner Name."

# 1. End-to-end attack on the language loss (targeted)
batch, _ = va.build_attack_batch(model, processor, image, prompt, target_text="Tesla Inc. India")
attack = va.MomentumIterativeFGSM(model, layout, targeted=True, eps=8/255, eps_step=2/255, steps=30)
adv_pv = attack.generate(batch)
adv_img = layout.save_image(adv_pv, batch["image_grid_thw"], "adv.png")
print(va.ask(model, processor, adv_img, prompt))

# 2. Prompt-agnostic attack on the vision encoder
vision = va.vision_tower(model)
x = va.encode_image(processor, vision, image)
attack = va.VisionFeatureAttack(vision, layout, eps=8/255, steps=100)
adv_pv = attack.generate(x.pixel_values, x.grid_thw, clean=x.output)

#    ...made more transferable (DI-FGSM input diversity + TV penalty)
attack = va.VisionFeatureAttack(vision, layout, eps=8/255, steps=100, diversity_prob=0.7, tv_weight=0.05)

#    ...or pulled towards another image's features (targeted / "recovery")
ref = va.encode_image(processor, vision, "images/ocr2.png", size=(768, 768))
adv_pv = attack.recover(x.pixel_values, x.grid_thw, ref.output)

# 3. Defenses (model-agnostic, PIL in / PIL out)
from vlm_adversarial import defenses
clean = defenses.chain("randomize", ("jpeg", {"quality": 75}), ("median", {"window_size": 3}))(adv_img)
print(compare_images(layout.to_image(x.pixel_values, x.grid_thw), adv_img))
```

For a web service, `vlm_adversarial.defenses.b64` exposes the same defenses
with base64 input/output and input validation.

## Test images

`images/` ships two synthetic documents (`ocr.png`, `ocr2.png`, regenerate with
`python scripts/make_sample_images.py`) and one public-domain sample invoice; see
`images/SOURCES.md`.

## Layout

| Module | Contents |
| --- | --- |
| `layout` | `QwenImageLayout`: clip bounds, eps scaling, temporal-frame symmetrization, differentiable patchify/unpatchify, `pixel_values` → PIL |
| `vlm` | `load_qwen`, `encode_image`, `build_attack_batch`, `ask` |
| `attacks` | `IterativeFGSM`, `MomentumIterativeFGSM` (LM loss), `VisionFeatureAttack` (encoder features) |
| `defenses` | JPEG, bit-depth, median, Gaussian, randomization (Xie et al. 2018), `chain`, `apply_defenses`; `defenses.b64` |
| `metrics` | `compare_images` (MSE/PSNR/SSIM/L∞), `feature_similarity` |

`notebooks/library_example.ipynb` walks through every feature; the other notebooks are the original research code.

## Tests

```bash
.venv/bin/pytest
```

The tests use tiny stand-in models and do not download Qwen weights.
