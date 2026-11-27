"""Top-down taxi, in the same body frame and metres as the bicycle model."""

import math

from PIL import Image, ImageDraw

PAINT = "#5de3dc"
GLASS = "#244658"
TYRE = "#152630"
RIM = "#c3d6d9"
TYRE_LENGTH_FRACTION = 0.14  # relative to the wheelbase
TYRE_WIDTH_FRACTION = 0.146  # relative to the track


def fitted_taxi_scale(params, length_px, width_px):
    """Pixels per metre that fit the body and turned wheels in a fixed UI slot."""
    tyre_radius = 0.5 * math.hypot(
        params.wheelbase * TYRE_LENGTH_FRACTION, params.track_width * TYRE_WIDTH_FRACTION
    )
    half_length = max(
        1.17 * params.front_axle_offset,  # nose
        1.14 * params.rear_axle_offset,   # tail
        max(params.front_axle_offset, params.rear_axle_offset) + tyre_radius,
    )
    half_width = max(0.60 * params.track_width, 0.5 * params.track_width + tyre_radius)
    return min(0.5 * length_px / half_length, 0.5 * width_px / half_width)


def wheel_poses(params, steering):
    """Centres (forward, left) and rolling angles, back then front, left then right."""
    curvature = math.tan(steering) / params.wheelbase
    half_track = params.track_width / 2
    wheels = []
    for left in (half_track, -half_track):
        wheels.append((-params.rear_axle_offset, left, 0.0))
    for left in (half_track, -half_track):
        # Both front wheels roll about the same turn centre on the rear axle.
        angle = math.atan2(params.wheelbase * curvature, 1.0 - left * curvature)
        wheels.append((params.front_axle_offset, left, angle))
    return wheels


def draw_taxi(
    image,
    centre,
    scale,
    heading,
    steering,
    params,
    *,
    show_axles=False,
    reversing=False,
):
    """Paste an antialiased car at a screen position, with heading in world radians."""
    front, rear = params.front_axle_offset, params.rear_axle_offset
    half_track = params.track_width / 2
    extent = math.hypot(1.22 * max(front, rear), 1.24 * half_track)
    margin = math.ceil(scale * extent) + 2
    x0, y0 = round(centre[0]) - margin, round(centre[1]) - margin
    size = 2 * margin + 1
    aa = 4
    sprite = Image.new("RGBA", (size * aa, size * aa))
    draw = ImageDraw.Draw(sprite)
    cos_h, sin_h = math.cos(heading), math.sin(heading)

    def project(along, left):
        return (
            aa * (centre[0] - x0 + scale * (cos_h * along - sin_h * left)),
            aa * (centre[1] - y0 - scale * (sin_h * along + cos_h * left)),
        )

    def body(points, fill):
        # Along is in units of the axle offset, left in units of half the track.
        vertices = [
            project(x * (front if x >= 0 else rear), y * half_track) for x, y in points
        ]
        draw.polygon(vertices, fill=fill)

    def stripe(x1, y1, x2, y2, fill, width):
        draw.line(
            (project(x1, y1), project(x2, y2)),
            fill=fill,
            width=max(1, round(aa * scale * width)),
        )

    # Short nose and rear overhangs leave the four tyres visible around the fenders.
    side = [
        (-1.14, 0.48),
        (-1.06, 0.66),
        (-0.76, 0.74),
        (-0.64, 1.03),
        (0.58, 1.03),
        (0.73, 0.75),
        (1.02, 0.66),
        (1.14, 0.50),
        (1.17, 0.28),
    ]
    body(side + [(x, -y) for x, y in reversed(side)], PAINT)
    body([(-0.62, -0.92), (0.55, -0.92), (0.38, -0.79), (-0.57, -0.79)], "#268c94")
    for s in (-1, 1):
        body(
            [
                (0.22, s * 0.87),
                (0.32, s * 1.08),
                (0.30, s * 1.20),
                (0.20, s * 1.18),
                (0.12, s * 0.92),
            ],
            "#36a4aa",
        )
        body(
            [(0.15, s * 0.86), (0.10, s * 0.94), (-0.38, s * 0.89), (-0.46, s * 0.80)],
            "#34646d",
        )
    # The front windshield is wider and deeper than the rear glass.
    body(
        [
            (0.22, -0.79),
            (0.52, -0.63),
            (0.56, -0.39),
            (0.56, 0.39),
            (0.52, 0.63),
            (0.22, 0.79),
        ],
        GLASS,
    )
    body([(0.28, 0.64), (0.48, 0.54), (0.51, 0.38), (0.32, 0.43)], "#6293a2")
    body([(-0.65, -0.62), (-0.44, -0.76), (-0.44, 0.76), (-0.65, 0.62)], GLASS)
    # Roof-mounted taxi light.
    body([(-0.17, -0.39), (-0.01, -0.39), (-0.01, 0.39), (-0.17, 0.39)], "#f4d376")
    for across in (-0.23, 0.06):
        body(
            [
                (-0.14, across),
                (-0.04, across),
                (-0.04, across + 0.10),
                (-0.14, across + 0.10),
            ],
            TYRE,
        )

    body(
        [
            (1.13, -0.28),
            (1.15, -0.20),
            (1.15, 0.20),
            (1.13, 0.28),
            (1.10, 0.20),
            (1.10, -0.20),
        ],
        GLASS,
    )
    body([(-1.09, -0.26), (-1.09, 0.26), (-1.13, 0.22), (-1.13, -0.22)], "#207d82")

    def lamp(x, y1, y2, side_sign, colour):
        body(
            [
                (x, side_sign * y1),
                (x, side_sign * y2),
                (x - 0.065, side_sign * (y2 + 0.05)),
                (x - 0.065, side_sign * y1),
            ],
            colour,
        )

    for side_sign in (-1, 1):
        lamp(1.10, 0.31, 0.53, side_sign, "#fcf4cd")
        lamp(-1.045, 0.31, 0.52, side_sign, "#fa8875")
        if reversing:
            lamp(-1.07, 0.15, 0.29, side_sign, "#ffffff")

    axle_colour = "#a6c4c7" if show_axles else TYRE
    for axle in (-rear, front):
        # In the inset the entire axle is visible. On the map only its ends show.
        if show_axles:
            stripe(axle, -half_track, axle, half_track, axle_colour, params.track_width * 0.034)
        else:
            for side_sign in (-1, 1):
                stripe(
                    axle,
                    side_sign * half_track * 0.67,
                    axle,
                    side_sign * half_track,
                    axle_colour,
                    params.track_width * 0.047,
                )

    half_length = 0.5 * params.wheelbase * TYRE_LENGTH_FRACTION
    half_width = 0.5 * params.track_width * TYRE_WIDTH_FRACTION
    # The chamfer leaves room for both shoulder edges inside the collision disc.
    contour = [
        (-1, -0.45),
        (-0.78, -1),
        (0.78, -1),
        (1, -0.45),
        (1, 0.45),
        (0.78, 1),
        (-0.78, 1),
        (-1, 0.45),
    ]

    def draw_wheel(along, left, angle):
        cosine, sine = math.cos(angle), math.sin(angle)

        def tyre_point(u, v):
            u, v = u * half_length, v * half_width
            return project(along + cosine * u - sine * v, left + sine * u + cosine * v)

        draw.polygon(
            [tyre_point(u, v) for u, v in contour],
            fill=TYRE,
            outline=RIM,
            width=max(1, round(aa * scale * half_width * 0.315)),
        )
        draw.line(
            (tyre_point(-0.63, 0), tyre_point(0.63, 0)),
            fill=RIM,
            width=max(1, round(aa * scale * half_width * 0.35)),
        )

    for along, left, angle in wheel_poses(params, steering):
        draw_wheel(along, left, angle)

    sprite = sprite.resize((size, size), Image.Resampling.LANCZOS)
    image.paste(sprite, (x0, y0), sprite)
