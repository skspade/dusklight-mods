"""Analytic, perspective G-buffers. Coordinates are in game-scale world units."""

import numpy as np

WIDTH, HEIGHT = 256, 192
NEAR, FAR = 1.0, 10000.0
FY = 1.5
FX = FY * HEIGHT / WIDTH
PROJECTION = np.array(
    [
        [FX, 0, 0, 0],
        [0, FY, 0, 0],
        [0, 0, NEAR / (FAR - NEAR), NEAR * FAR / (FAR - NEAR)],
        [0, 0, -1, 0],
    ],
    np.float32,
)


def buffers(scene, eye_x):
    y, x = np.indices((HEIGHT, WIDTH))
    ray = np.stack(
        (
            ((x + 0.5) / WIDTH * 2 - 1) / FX,
            (1 - (y + 0.5) / HEIGHT * 2) / FY,
            -np.ones_like(x),
        ),
        -1,
    )
    eye = np.array([eye_x, 0, 0])
    distance = np.full((HEIGHT, WIDTH), np.inf)
    normal = np.zeros((HEIGHT, WIDTH, 4), np.float32)
    color = np.full((HEIGHT, WIDTH, 4), 0.55, np.float32)
    color[..., 3] = 1

    def plane(axis, position, sign, rgb, inside=None):
        t = (position - eye[axis]) / ray[..., axis]
        visible = (t > NEAR) & (t < distance)
        point = eye + ray * t[..., None]
        if inside is not None:
            visible &= inside(point)
        distance[visible] = t[visible]
        packed = np.array([0.5, 0.5, 0.5, 1])
        packed[axis] += sign * 0.5
        normal[visible] = packed
        color[visible, :3] = rgb

    plane(2, -620, 1, (0.46, 0.44, 0.42))
    plane(1, -120, 1, (0.58, 0.56, 0.51))
    if scene == "cornell":
        plane(1, 140, -1, (0.83, 0.81, 0.72))
        plane(0, -165, 1, (0.92, 0.12, 0.08))
        plane(0, 165, -1, (0.12, 0.8, 0.2))

        def box(x0, x1, top, z0, z1):
            plane(
                2,
                z1,
                1,
                (0.72, 0.67, 0.61),
                lambda p: (p[..., 0] >= x0) & (p[..., 0] <= x1) & (p[..., 1] <= top),
            )
            plane(
                1,
                top,
                1,
                (0.82, 0.8, 0.74),
                lambda p: (
                    (p[..., 0] >= x0)
                    & (p[..., 0] <= x1)
                    & (p[..., 2] >= z0)
                    & (p[..., 2] <= z1)
                ),
            )
            for xx, sign in [(x0, -1), (x1, 1)]:
                plane(
                    0,
                    xx,
                    sign,
                    (0.52, 0.49, 0.47),
                    lambda p: (
                        (p[..., 1] <= top) & (p[..., 2] >= z0) & (p[..., 2] <= z1)
                    ),
                )

        box(-95, -28, -32, -460, -350)
        box(18, 88, 33, -530, -422)
    else:
        for z, spacing in [(-370, 23), (-260, 17), (-185, 14)]:

            def blades(p):
                h = (p[..., 1] + 120) / 120
                center = (p[..., 0] - 18 * h + spacing / 2) % spacing - spacing / 2
                return (h >= 0) & (h < 1) & (np.abs(center) < 1.8 * (1 - h))

            plane(2, z, 1, (0.1, 0.78, 0.14), blades)
    depth = (NEAR * (FAR / distance - 1) / (FAR - NEAR)).clip(0, 1).astype("f4")
    return (
        depth,
        (normal * 255).round().astype("u1"),
        (color * 255).round().astype("u1"),
    )
