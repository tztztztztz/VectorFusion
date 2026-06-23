import math
import os
import shutil

import torch
import pydiffvg
import imageio.v2 as imageio

from sd_utils import load_stable_diffusion_pipeline
from sds_utils import sds_loss
from render_utils import render_path


def icon_prompt(prompt):
    return prompt + " ,minimal flat 2d vector icon. lineal color. on a white background. trending on artstation"


def _random_step(point, radius=0.05):
    angle = torch.rand(()) * (2.0 * math.pi)
    length = torch.rand(()) * radius
    offset = torch.stack((torch.cos(angle), torch.sin(angle))) * length
    return (point + offset).clamp(0.0, 1.0)


def _init_random_walk_path(num_segments=4, radius=0.0333):
    path_points = []
    p0 = torch.rand(2)
    path_points.append(p0)

    for segment_idx in range(num_segments):
        p1 = _random_step(p0, radius=radius)
        p2 = _random_step(p1, radius=radius)
        p3 = _random_step(p2, radius=radius)

        path_points.append(p1)
        path_points.append(p2)

        if segment_idx < num_segments - 1:
            path_points.append(p3)
            p0 = p3

    return torch.stack(path_points)


def _init_circle_path(num_segments=4, radius=0.0333):
    center = torch.rand(2)
    angles = torch.arange(num_segments * 3, dtype=torch.float32)
    angles = angles * (2.0 * math.pi / (num_segments * 3))
    unit_circle = torch.stack((torch.cos(angles), torch.sin(angles)), dim=1)
    return (center + unit_circle * radius).clamp(0.0, 1.0)


def init_path(N=16, segment_init="random_walk"):
    """
    Random init N SVG paths.
    Each path is consisted of 4 segments. Path is closed.
    Each segment is a cubic bezier curve with 4 control points.
    So there is 12 points in total for each path.
    The start points randomly generated between [0, 1] for x and y coordinates,
    And the following points are generated with a random radium 0.05 resepct to the previous point. The direction is random.

    For each path, the color is randomly generated between [0, 1] for r, g, b channels. and alpha is randomly generated between [0.7, 1.0]
    The background color is randomly generated between [0, 1] for r, g, b channels.

    Returns:
        points: list of tensor, (12, 2)
        colors: list of tensor, (4,)
        background_color: tensor, (3,)
    """
    if N <= 0:
        raise ValueError("N must be positive")
    if segment_init not in {"random_walk", "circle", "blob"}:
        raise ValueError("segment_init must be one of: random_walk, circle, blob")

    points = []
    colors = []
    for _ in range(N):
        if segment_init == "random_walk":
            points.append(_init_random_walk_path())
        else:
            points.append(_init_circle_path())

        rgb = torch.rand(3)
        alpha = torch.empty(1).uniform_(0.7, 1.0)
        colors.append(torch.cat((rgb, alpha)))

    background_color = torch.rand(3)
    return points, colors, background_color


def make_optimizable_params(points, colors, background_color):
    points = [point.detach().clone().requires_grad_(True) for point in points]
    colors = [color.detach().clone().requires_grad_(True) for color in colors]
    background_color = background_color.detach().clone().requires_grad_(True)
    return points, colors, background_color


def clamp_svg_params(points, colors, background_color):
    with torch.no_grad():
        for point in points:
            point.clamp_(0.0, 1.0)
        for color in colors:
            color[:3].clamp_(0.0, 1.0)
            color[3].clamp_(0.05, 1.0)
        background_color.clamp_(0.0, 1.0)


def image_to_uint8_frame(image, gamma=2.2):
    frame = image.detach().cpu().clamp(0.0, 1.0)
    frame = frame.pow(1.0 / gamma)
    return (frame * 255.0).round().to(torch.uint8).numpy()


def control_point_lr(step, num_steps, warmup_steps=250):
    start_lr = 0.02
    peak_lr = 0.2
    final_lr = 0.05

    if step < warmup_steps:
        warmup_ratio = step / max(1, warmup_steps - 1)
        return start_lr + warmup_ratio * (peak_lr - start_lr)

    decay_steps = max(1, num_steps - warmup_steps - 1)
    decay_ratio = min(1.0, (step - warmup_steps) / decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return final_lr + cosine * (peak_lr - final_lr)


def set_optimizer_lrs(optimizer, base_lr, canvas_scale):
    optimizer.param_groups[0]["lr"] = base_lr / 100
    optimizer.param_groups[1]["lr"] = base_lr / 20.0
    optimizer.param_groups[2]["lr"] = base_lr / 200.0


def mean_abs_grad(parameters):
    grads = [
        parameter.grad.detach().abs().mean()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not grads:
        return 0.0
    return torch.stack(grads).mean().item()


def optimize_svg_with_sds(
    prompt,
    pipeline,
    num_paths=16,
    num_steps=200,
    width=600,
    height=600,
    output_dir="results/sds",
    guidance_scale=100.0,
    segment_init="random_walk",
):
    points, colors, background_color = init_path(num_paths, segment_init=segment_init)
    points, colors, background_color = make_optimizable_params(
        points,
        colors,
        background_color,
    )

    optimizer = torch.optim.Adam(
        [
            {"params": points, "lr": 0.02 / max(width, height)},
            {"params": colors, "lr": 0.02 / 20.0},
            {"params": [background_color], "lr": 0.02 / 200.0},
        ]
    )

    if os.path.isdir(output_dir):
        for name in os.listdir(output_dir):
            path = os.path.join(output_dir, name)
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    else:
        os.makedirs(output_dir, exist_ok=True)

    frames = []
    init_image = render_path(
        points,
        colors,
        background_color,
        width=width,
        height=height,
    )
    pydiffvg.imwrite(
        init_image.detach().cpu(),
        os.path.join(output_dir, "init.png"),
        gamma=2.2,
    )
    frames.append(image_to_uint8_frame(init_image))

    for step in range(num_steps):
        base_lr = control_point_lr(step, num_steps)
        set_optimizer_lrs(optimizer, base_lr, canvas_scale=max(width, height))
        optimizer.zero_grad()
        image = render_path(
            points,
            colors,
            background_color,
            width=width,
            height=height,
        )
        loss = sds_loss(prompt, image, pipeline, guidance_scale=guidance_scale)
        loss.backward()
        point_grad = mean_abs_grad(points)
        color_grad = mean_abs_grad(colors)
        bg_grad = mean_abs_grad([background_color])
        optimizer.step()
        clamp_svg_params(points, colors, background_color)

        frames.append(image_to_uint8_frame(image))
        if step == 0 or (step + 1) % 10 == 0 or step == num_steps - 1:
            point_lr = optimizer.param_groups[0]["lr"]
            color_lr = optimizer.param_groups[1]["lr"]
            bg_lr = optimizer.param_groups[2]["lr"]
            print(
                f"step {step:04d} "
                f"base_lr={base_lr:.6f} point_lr={point_lr:.6f} "
                f"point_grad={point_grad:.3e} "
                f"point_lr_grad={point_lr * point_grad:.3e} "
                f"color_grad={color_grad:.3e} "
                f"color_lr_grad={color_lr * color_grad:.3e} "
                f"bg_grad={bg_grad:.3e} "
                f"bg_lr_grad={bg_lr * bg_grad:.3e}"
            )

    final_image = render_path(
        points,
        colors,
        background_color,
        width=width,
        height=height,
    )
    pydiffvg.imwrite(
        final_image.detach().cpu(),
        os.path.join(output_dir, "final.png"),
        gamma=2.2,
    )
    frames.append(image_to_uint8_frame(final_image))
    imageio.mimsave(os.path.join(output_dir, "optimization.mp4"), frames, fps=12)
    return points, colors, background_color, final_image


def main():
    prompt = icon_prompt(os.environ.get("VECTORFUSION_PROMPT", "A pig wearing a backpack "))
    pipe = load_stable_diffusion_pipeline()
    pydiffvg.set_use_gpu(torch.cuda.is_available())

    num_paths = int(os.environ.get("VECTORFUSION_NUM_PATHS", 128))
    num_steps = int(os.environ.get("VECTORFUSION_SDS_STEPS", 2000))
    width = int(os.environ.get("VECTORFUSION_WIDTH", 600))
    height = int(os.environ.get("VECTORFUSION_HEIGHT", 600))
    output_dir = os.environ.get("VECTORFUSION_OUTPUT_DIR", "results/sds")
    guidance_scale = float(os.environ.get("VECTORFUSION_SDS_GUIDANCE_SCALE", 100.0))
    segment_init = os.environ.get("VECTORFUSION_SEGMENT_INIT", "circle")

    optimize_svg_with_sds(
        prompt,
        pipe,
        num_paths=num_paths,
        num_steps=num_steps,
        width=width,
        height=height,
        output_dir=output_dir,
        guidance_scale=guidance_scale,
        segment_init=segment_init,
    )

if __name__ == "__main__":
    main()
