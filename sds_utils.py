import torch
from torchvision import transforms


def _augment_image(image, image_size):
    augment = transforms.Compose(
        [
            transforms.RandomPerspective(distortion_scale=0.5, p=0.7),
            transforms.RandomCrop(
                size=(image_size, image_size),
                pad_if_needed=True,
                padding_mode="reflect",
            ),
        ]
    )
    return augment(image)


def _pipeline_device(pipeline):
    if hasattr(pipeline, "_execution_device"):
        return pipeline._execution_device
    return next(pipeline.unet.parameters()).device


def _pipeline_dtype(pipeline):
    return next(pipeline.unet.parameters()).dtype


def _normalize_prompt(prompt, batch_size):
    if isinstance(prompt, str):
        return [prompt] * batch_size
    if len(prompt) != batch_size:
        raise ValueError("prompt must be a string or a sequence with one prompt per image")
    return list(prompt)


def _encode_prompt(prompt, pipeline, device, dtype, batch_size):
    prompt = _normalize_prompt(prompt, batch_size)

    if hasattr(pipeline, "encode_prompt"):
        prompt_embeds, negative_prompt_embeds = pipeline.encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=None,
        )
        return torch.cat([negative_prompt_embeds, prompt_embeds], dim=0).to(dtype=dtype)

    text_inputs = pipeline.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    uncond_inputs = pipeline.tokenizer(
        [""] * batch_size,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        return_tensors="pt",
    )
    text_input_ids = torch.cat(
        [uncond_inputs.input_ids, text_inputs.input_ids],
        dim=0,
    ).to(device)
    return pipeline.text_encoder(text_input_ids)[0].to(dtype=dtype)


def _prepare_image(image, device, dtype):
    if image.ndim == 3:
        image = image.permute(2, 0, 1).unsqueeze(0)
    elif image.ndim == 4 and image.shape[-1] == 3:
        image = image.permute(0, 3, 1, 2)
    elif image.ndim != 4:
        raise ValueError("image must have shape (H, W, 3), (B, H, W, 3), or (B, 3, H, W)")

    if image.shape[1] != 3:
        raise ValueError("image must have 3 color channels")

    image = image.to(device=device, dtype=dtype)
    image = image.clamp(0.0, 1.0)
    image = _augment_image(image, 512)
    return image * 2.0 - 1.0


def sds_loss(prompt, image, pipeline, guidance_scale=100.0):
    """
    Compute the loss between a text prompt and an rastered image using Stable Diffusion. 
    We using Score distillation sampling to do it.
    
    Specially:
    1. use VAE to encode the image to a latent space x_0.
    2. sample a timestep [50, 950] t.
    3. sample a noise eps according to timestep t.
    4. compute the noised input x_t according to x_0 and eps.
    5. use the pipeline to predict the noise eps_theta.
    6. construct the surrogate loss
        grad = (eps_theta - eps)
        sds_loss = (grad.detach() * x_0).sum()

    Args:
        prompt: str, the text prompt to generate the image
        image: rasterized image tensor, (H, W, 3)
        pipeline: diffusers.StableDiffusionPipeline, a pretrained stable diffusion pipeline

    Returns:
        loss: surrogate sds_loss, a scalar tensor
    """
    device = _pipeline_device(pipeline)
    unet_dtype = _pipeline_dtype(pipeline)
    vae_dtype = torch.float32
    min_step = 50
    max_step = 950

    image = _prepare_image(image, device=device, dtype=vae_dtype)

    # Freeze Stable Diffusion. SDS should optimize the image producer, not SD.
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.unet.requires_grad_(False)
    pipeline.vae.to(dtype=vae_dtype)

    with torch.no_grad():
        prompt_embeds = _encode_prompt(
            prompt,
            pipeline,
            device,
            unet_dtype,
            image.shape[0],
        )

    posterior = pipeline.vae.encode(image).latent_dist
    latents = posterior.sample() * pipeline.vae.config.scaling_factor

    num_train_timesteps = pipeline.scheduler.config.num_train_timesteps
    low = min(min_step, num_train_timesteps - 1)
    high = min(max_step, num_train_timesteps - 1)
    timestep = torch.randint(
        low,
        high + 1,
        (latents.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noise = torch.randn_like(latents)
    noisy_latents = pipeline.scheduler.add_noise(latents, noise, timestep)

    latent_model_input = torch.cat([noisy_latents] * 2).to(dtype=unet_dtype)
    timestep_model_input = torch.cat([timestep] * 2)

    with torch.no_grad():
        noise_pred = pipeline.unet(
            latent_model_input,
            timestep_model_input,
            encoder_hidden_states=prompt_embeds,
        ).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
        noise_pred = noise_pred.to(dtype=latents.dtype)

    alphas_cumprod = pipeline.scheduler.alphas_cumprod.to(
        device=device,
        dtype=latents.dtype,
    )
    weight = 1.0 - alphas_cumprod[timestep]
    while weight.ndim < latents.ndim:
        weight = weight.view(*weight.shape, 1)

    grad = weight * (noise_pred - noise)
    grad = torch.nan_to_num(grad)

    return (grad.detach() * latents).sum() / latents.shape[0]
