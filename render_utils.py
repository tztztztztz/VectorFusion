
import torch
import pydiffvg


def render_path(points, colors, background_color, width=600, height=600):
    """
    Render a SVG path with given points and colors.

    We firstly use points and colors to generate a image using diffvg.
    Then we use background_color to fill the background of the image.
    
    Args:
        points: list of tensor, (12, 2)
        colors: list of tensor, (4,)
        background_color: tensor, (3,)

    Returns:
        image tensor
    """
    if len(points) != len(colors):
        raise ValueError("points and colors must have the same length")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    device = pydiffvg.get_device()
    background_color = torch.as_tensor(
        background_color,
        dtype=torch.float32,
        device=device,
    )
    if background_color.shape != (3,):
        raise ValueError("background_color must have shape (3,)")

    shapes = []
    shape_groups = []
    num_control_points = torch.tensor([2, 2, 2, 2], dtype=torch.int32, device=device)

    for idx, (path_points, color) in enumerate(zip(points, colors)):
        path_points = torch.as_tensor(path_points, dtype=torch.float32, device=device)
        color = torch.as_tensor(color, dtype=torch.float32, device=device)

        if path_points.shape != (12, 2):
            raise ValueError("each path points tensor must have shape (12, 2)")
        if color.shape != (4,):
            raise ValueError("each color tensor must have shape (4,)")

        canvas_points = path_points.clone()
        canvas_points[:, 0] *= width
        canvas_points[:, 1] *= height

        path = pydiffvg.Path(
            num_control_points=num_control_points,
            points=canvas_points,
            stroke_width=torch.tensor(1.0, dtype=torch.float32, device=device),
            is_closed=True,
        )
        shapes.append(path)

        shape_groups.append(
            pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([idx], dtype=torch.int32, device=device),
                fill_color=color,
                stroke_color=None,
            )
        )

    scene_args = pydiffvg.RenderFunction.serialize_scene(
        width,
        height,
        shapes,
        shape_groups,
    )
    render = pydiffvg.RenderFunction.apply
    image = render(
        width,
        height,
        2,
        2,
        0,
        None,
        *scene_args,
    )

    # compose with background color
    alpha = image[:, :, 3:4]
    rgb = image[:, :, :3]
    return alpha * rgb + (1.0 - alpha) * background_color.view(1, 1, 3)


