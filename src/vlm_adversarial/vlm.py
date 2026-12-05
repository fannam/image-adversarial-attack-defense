"""Thin helpers around a Hugging Face Qwen-VL model + processor."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import torch
from PIL import Image

ImageLike = Union[str, Path, Image.Image]

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


def load_qwen(model_id: str = DEFAULT_MODEL_ID, device: str | None = None, dtype=torch.float32):
    """Load a Qwen VLM and its processor. Requires the ``qwen`` extra (``transformers``)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def load_image(image: ImageLike, size: tuple[int, int] | None = None) -> Image.Image:
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = img.convert("RGB")
    return img.resize(size) if size else img


def vision_tower(model):
    """Return the vision encoder of a Qwen-VL model (``model.model.visual``)."""
    inner = getattr(model, "model", model)
    if hasattr(inner, "visual"):
        return inner.visual
    if hasattr(model, "visual"):
        return model.visual
    raise AttributeError("could not find a `.visual` vision encoder on this model")


@dataclass
class VisionInputs:
    pixel_values: torch.Tensor
    grid_thw: torch.Tensor
    output: Any  # vision encoder output (has .last_hidden_state and .pooler_output)


@torch.no_grad()
def encode_image(processor, vision, image: ImageLike, size: tuple[int, int] | None = None, device=None) -> VisionInputs:
    """Preprocess ``image`` and run it through the vision encoder."""
    device = device or next(vision.parameters()).device
    inputs = processor.image_processor(images=load_image(image, size), return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    grid_thw = inputs["image_grid_thw"].to(device)
    out = vision(hidden_states=pixel_values, grid_thw=grid_thw)
    return VisionInputs(pixel_values, grid_thw, out)


def _user_message(image, prompt: str) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]


@torch.no_grad()
def build_attack_batch(
    model,
    processor,
    image: ImageLike,
    prompt: str,
    *,
    target_text: str | None = None,
    max_new_tokens: int = 128,
    add_eos: bool = True,
) -> tuple[dict, str]:
    """Build a teacher-forced batch whose ``labels`` cover only the answer tokens.

    * ``target_text=None`` (untargeted): the answer is the model's own greedy
      output on the clean image; an attack should push *away* from it.
    * ``target_text="..."`` (targeted): the answer is ``target_text``; an attack
      should pull *towards* it.

    Returns ``(batch, reference_text)``.
    """
    device = model.device
    image = load_image(image)
    prompt_str = processor.apply_chat_template(_user_message(image, prompt), tokenize=False, add_generation_prompt=True)
    prompt_inputs = processor(text=[prompt_str], images=[image], return_tensors="pt").to(device)
    prompt_len = prompt_inputs["input_ids"].shape[1]
    tok = processor.tokenizer

    if target_text is None:
        gen = model.generate(**prompt_inputs, max_new_tokens=max_new_tokens, do_sample=False)
        target_ids = gen[:, prompt_len:]
        reference_text = tok.decode(target_ids[0], skip_special_tokens=True)
    else:
        reference_text = target_text
        target_ids = tok(target_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        if add_eos and tok.eos_token_id is not None:
            eos = torch.tensor([[tok.eos_token_id]], device=device, dtype=target_ids.dtype)
            target_ids = torch.cat([target_ids, eos], dim=1)

    input_ids = torch.cat([prompt_inputs["input_ids"], target_ids], dim=1)
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    batch = {
        "pixel_values": prompt_inputs["pixel_values"],
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }
    for key in ("image_grid_thw", "grid_thw"):
        if key in prompt_inputs:
            batch[key] = prompt_inputs[key]
    if "mm_token_type_ids" in prompt_inputs:
        mm = prompt_inputs["mm_token_type_ids"]
        pad = torch.zeros((1, target_ids.shape[1]), dtype=mm.dtype, device=device)
        batch["mm_token_type_ids"] = torch.cat([mm, pad], dim=1)
    return batch, reference_text


@torch.no_grad()
def ask(model, processor, image: ImageLike, prompt: str, max_new_tokens: int = 128) -> str:
    """Greedy-decode the model's answer to ``prompt`` about ``image``."""
    image = load_image(image)
    inputs = processor.apply_chat_template(
        _user_message(image, prompt), tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(
        out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
