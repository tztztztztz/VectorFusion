import os
from functools import lru_cache
from typing import Any

import torch
from PIL import Image


DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_NUM_INFERENCE_STEPS = 50

_pipeline = None

def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _default_dtype(device: str) -> torch.dtype:
    return torch.float16 if device.startswith("cuda") else torch.float32


@lru_cache(maxsize=1)
def _load_stable_diffusion_pipeline(model_id: str, device: str) -> Any:
    try:
        from diffusers import PNDMScheduler, StableDiffusionPipeline
    except ImportError as exc:
        raise ImportError(
            "generate_target_image requires diffusers. Install the project "
            "dependencies before generating images."
        ) from exc

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=_default_dtype(device),
    )
    pipe.scheduler = PNDMScheduler.from_config(
        pipe.scheduler.config,
        skip_prk_steps=False,
    )
    pipe = pipe.to(device)

    if device.startswith("cuda"):
        pipe.enable_attention_slicing()

    return pipe


def load_stable_diffusion_pipeline():
    """
    Load a stable diffusion pipeline.
    """
    model_id = os.environ.get("DEFAULT_MODEL_ID", DEFAULT_MODEL_ID)
    device = os.environ.get("VECTORFUSION_DEVICE", _default_device())
    global _pipeline
    if _pipeline is None:
        _pipeline = _load_stable_diffusion_pipeline(model_id, device)
    return _pipeline


def generate_target_image(prompt: str, pipe) -> Image.Image:
    """
    Generate an image from a text prompt.

    Uses Stable Diffusion through the diffusers library with a PNDM scheduler
    configured to keep its pseudo Runge-Kutta warmup steps and the default
    classifier-free guidance scale of 7.5.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    device = os.environ.get("VECTORFUSION_DEVICE", _default_device())
    num_inference_steps = int(
        os.environ.get("VECTORFUSION_NUM_INFERENCE_STEPS", DEFAULT_NUM_INFERENCE_STEPS)
    )
    guidance_scale = float(
        os.environ.get("VECTORFUSION_GUIDANCE_SCALE", DEFAULT_GUIDANCE_SCALE)
    )

    generator = None
    seed = os.environ.get("VECTORFUSION_SEED")
    if seed is not None:
        generator_device = "cuda" if device.startswith("cuda") else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(int(seed))

    with torch.inference_mode():
        result = pipe(
            prompt=prompt.strip(),
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )

    return result.images[0]


if __name__ == "__main__":
    prompt = os.environ.get(
        "VECTORFUSION_PROMPT",
        "a clean vector-style illustration of a small red house under a blue sky",
    )
    output_path = os.environ.get("VECTORFUSION_OUTPUT", "target_image.png")

    image = generate_target_image(prompt)
    image.save(output_path)
    print(f"Saved generated image to {output_path}")
