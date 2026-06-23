# Minimal VectorFusion Implementation

- This is **not** the official VectorFusion implementation. It is a small learning project that reproduces the core idea: optimize SVG Bezier paths with differentiable rendering and Stable Diffusion score distillation sampling.

[Reference Implementation](https://github.com/ximinng/VectorFusion-pytorch)

## Results

Optimization videos:

<table>
  <tr>
    <td align="center"><img src="assets/a_dog_256.gif" alt="Dog SVG optimization" width="256"></td>
    <td align="center"><img src="assets/a_pig_with_backpack_256.gif" alt="Pig with backpack SVG optimization" width="256"></td>
  </tr>
  <tr>
    <td align="center">A dog</td>
    <td align="center">A pig with backpack</td>
  </tr>
</table>

Smaller 128x128 GIFs are also available in `assets/`.

## Installation

### Setup Python Environment

```bash
uv sync
source .venv/bin/activate
```

### Build DiffVG

This project uses `pydiffvg` for differentiable SVG rasterization.

```bash
git clone --recursive https://github.com/BachiLi/diffvg
cd diffvg
python setup.py install
cd ..
```

You also need access to the Stable Diffusion model used by `diffusers`, currently:

```text
runwayml/stable-diffusion-v1-5
```

## Usage

Run the SVG SDS optimizer:

```bash
uv run python main.py
```


## Implementation Notes

### SVG Parameters

Each shape is a closed path made from four cubic Bezier segments:

```text
num_control_points = [2, 2, 2, 2]
points shape       = (12, 2)
color shape        = (4,)  # RGBA
```

The path points are optimized in normalized coordinates `[0, 1]`, then scaled to the canvas size only when rendering with DiffVG.

### DiffVG Rendering

`pydiffvg.RenderFunction` returns an RGBA image. The project composites that image over an optimizable RGB background:

```python
alpha = image[:, :, 3:4]
rgb = image[:, :, :3]
image = alpha * rgb + (1.0 - alpha) * background_color
```

This keeps the full rendering path differentiable with respect to points, fill colors, and background color.

### SDS Loss

The SDS loss follows the standard Stable Diffusion gradient form:

```text
rendered image
-> augmentation
-> VAE encode
-> sample timestep and noise
-> add noise
-> UNet noise prediction
-> classifier-free guidance
-> grad = (1 - alpha_t) * (noise_pred - noise)
-> surrogate loss on latents
```

For the current `PNDMScheduler`, `scheduler.init_noise_sigma == 1.0`, so multiplying latents by it does not change the result. It matters for some other schedulers, such as Euler.

### Augmentation

Before VAE encoding, the rendered image is augmented with:

```text
RandomPerspective
RandomCrop with reflect padding to 512x512
```

This matches the reference idea that SDS should guide a robust object, not a brittle single fixed raster view.

## Important Hyperparameters

This project is very sensitive to optimization settings. The most important finding is that SVG SDS quality is not controlled by the loss formula alone. Good results depend heavily on:

```text
initialization method
number of paths
number of optimization steps
point/color/background learning rates
SDS classifier-free guidance scale
```

A good baseline is:

```bash
VECTORFUSION_SEGMENT_INIT=circle
VECTORFUSION_NUM_PATHS=128
VECTORFUSION_SDS_STEPS=2000
VECTORFUSION_SDS_GUIDANCE_SCALE=100
```

### Optimization Steps

Iteration count is critical. `500` SDS steps is usually too short and often gives incomplete or noisy images. Better results came from longer runs:

```text
200 steps: debugging only
500 steps: often poor
1000 steps: reasonable starting point
2000 steps: much better for SDS from scratch
```

This matters because each SDS step uses a random diffusion timestep and random noise. The gradient is useful but noisy, so the semantic signal needs many iterations to accumulate.

### Number of Paths

The number of paths controls the capacity of the SVG. Too few paths cannot represent the object, even if the SDS signal is good.

Useful settings:

```text
16 paths:  failed, sensitive to initilization
64 paths:  faster, but limited detail
128 paths: better quality baseline
```

The reference VectorFusion config uses `128` paths by default.

### Guidance Scale

The SDS guidance scale is much larger than normal Stable Diffusion image sampling. Normal image generation often uses CFG around `7.5`, but SDS optimization worked much better with:

```text
guidance_scale = 100
```

In SDS, CFG controls the strength of the text-conditioned gradient:

```text
noise_pred = noise_uncond + cfg * (noise_text - noise_uncond)
```

Because SVG optimization receives this signal indirectly through the VAE, UNet, and differentiable renderer, a strong guidance scale is important for prompt following.

### Reference Scale

The reference VectorFusion pipeline often gets stronger results because it uses a larger optimization recipe:

```text
LIVE image-to-SVG reconstruction phase
then 1000 SDS fine-tuning steps
path reinitialization
self-intersection regularization
```

This project skips the full LIVE reconstruction phase and optimizes mostly from scratch with SDS, so more SDS iterations and careful hyperparameters are especially important.

### Initialization

Initialization has a large effect on result quality. For this project, `circle` initialization works better than `random_walk` for filled closed paths.

`circle` initialization starts each path as a compact blob with visible area, smooth geometry, and useful color coverage. This gives SDS a stable primitive to move and recolor. In contrast, `random_walk` can create tiny, tangled, or nearly self-overlapping paths, so the optimizer may waste many iterations just making the paths usable.

Recommended default:

```bash
VECTORFUSION_SEGMENT_INIT=circle
```

Use `random_walk` mainly for ablation or debugging.

### Learning Rate

The control point schedule is based on the reference sketch schedule:

```text
warm up from 0.02 to 0.2
cosine decay toward 0.05
```

Because this project optimizes normalized coordinates, the point learning rate should be interpreted relative to the canvas size. Color uses a lower rate, and background uses an even lower rate:

```text
point: base_lr / 100
color: base_lr / 20
background: base_lr / 200
```

## Differences from VectorFusion-pytorch

The main differences from the reference implementation are:

- This project is a compact educational implementation.
- It does not implement the full text-to-image-to-SVG LIVE reconstruction pipeline.
- It does not progressively add path groups during reconstruction.
- It does not currently reinitialize low-opacity or tiny-area paths during SDS.
- It does not include the iconography self-intersection loss.
- It optimizes normalized coordinates instead of absolute pixel coordinates.

Despite these simplifications, it demonstrates the core mechanism: differentiable SVG rendering plus Stable Diffusion SDS gradients can optimize vector paths directly from a text prompt.
