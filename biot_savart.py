"""Reconstructed from the Lab 8 PDF appendix, section 8.1.

The standalone CLI prints numerical results. Use build_lab8_report.py for ROOT
plots. The original optional plot_field helper was not included in the PDF.
"""
import argparse
import math
from collections.abc import Callable
Vector = tuple[float, float, float]
Curve = Callable[[float], Vector]
MU_0 = 4.0 * math.pi * 1e-7


def magnetic_field(point: Vector, current: float, wire: Curve, tangent: Curve,
                   start: float, stop: float, intervals: int = 1000) -> Vector:
    """Return (Bx, By, Bz) for a parameterized wire in vacuum.
    wire(u) is the source position and tangent(u) is its derivative with
    respect to u. Positive current flows in the increasing-u direction.
    The observation point must be off the wire.
    """
    if intervals < 2 or intervals % 2:
        raise ValueError("Simpson's rule requires a positive even interval count.")
    if not all(map(math.isfinite, (*point, current, start, stop))) or start >= stop:
        raise ValueError("Use finite inputs and an increasing parameter range.")
    step = (stop - start) / intervals
    weighted_x = weighted_y = weighted_z = 0.0
    for index in range(intervals + 1):
        u = stop if index == intervals else start + index * step
        wx, wy, wz = wire(u)
        tx, ty, tz = tangent(u)
        # R points from the current element to the observation point.
        rx, ry, rz = point[0] - wx, point[1] - wy, point[2] - wz
        distance = math.hypot(rx, ry, rz)
        if distance == 0:
            raise ValueError("The thin-wire field is singular on the wire.")
        # Simpson weights are 1, 4, 2, 4, ..., 2, 4, 1.
        weight = 1 if index in (0, intervals) else (4 if index % 2 else 2)
        scale = weight / distance**3
        # The vector cross product also covers points on the loop axis.
        weighted_x += scale * (ty * rz - tz * ry)
        weighted_y += scale * (tz * rx - tx * rz)
        weighted_z += scale * (tx * ry - ty * rx)
    factor = MU_0 * current * step / (12.0 * math.pi)
    return factor * weighted_x, factor * weighted_y, factor * weighted_z


def circular_loop_field(point: Vector, radius: float, current: float,
                        intervals: int = 1000) -> Vector:
    """Field of a loop centered at the origin in the xy plane."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Loop radius must be finite and positive.")
    x, y, z = point
    if z == 0 and math.isclose(math.hypot(x, y), radius, rel_tol=1e-14):
        raise ValueError("Choose an observation point off the loop wire.")
    def wire(phi: float) -> Vector:
        return radius * math.cos(phi), radius * math.sin(phi), 0.0
    def tangent(phi: float) -> Vector:
        return -radius * math.sin(phi), radius * math.cos(phi), 0.0
    return magnetic_field(point, current, wire, tangent, 0.0, 2.0 * math.pi, intervals)


def straight_wire_field(distance: float, half_length: float, current: float,
                        intervals: int = 1000) -> Vector:
    """Return the field at (distance, 0, 0) from a wire on the z-axis.
    The wire extends from z=-half_length to z=half_length, with positive
    current flowing in the +z direction.
    """
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("Distance from the wire must be finite and positive.")
    if not math.isfinite(half_length) or half_length <= 0:
        raise ValueError("Wire half-length must be finite and positive.")
    def wire(z: float) -> Vector:
        return 0.0, 0.0, z
    def tangent(_: float) -> Vector:
        return 0.0, 0.0, 1.0
    return magnetic_field(
        (distance, 0.0, 0.0), current, wire, tangent,
        -half_length, half_length, intervals
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=("loop", "straight"), default="loop",
                        help="wire geometry to calculate (default: loop)")
    parser.add_argument("--point", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        default=(0.0, 0.0, 0.05),
                        help="loop observation point in meters")
    parser.add_argument("--radius", type=float, default=0.1, help="loop radius in meters")
    parser.add_argument("--distance", type=float, default=0.1,
                        help="straight-wire observation distance along +x in meters")
    parser.add_argument("--half-length", type=float, default=0.1,
                        help="straight-wire half-length L in meters (total length is 2L)")
    parser.add_argument("--current", type=float, default=1.0, help="current in amperes")
    parser.add_argument("--intervals", type=int, default=1000, help="even Simpson interval count")
    parser.add_argument("--no-plot", action="store_true",
                        help="accepted for compatibility, this command always runs without plots")
    args = parser.parse_args()
    try:
        if args.geometry == "loop":
            point = tuple(args.point)
            bx, by, bz = circular_loop_field(
                point, args.radius, args.current, args.intervals
            )
        else:
            point = (args.distance, 0.0, 0.0)
            bx, by, bz = straight_wire_field(
                args.distance, args.half_length, args.current, args.intervals
            )
    except ValueError as error:
        parser.error(str(error))
    print(f"Observation point: {point} m")
    print(f"B = ({bx:.9e}, {by:.9e}, {bz:.9e}) T")
    print(f"|B| = {math.hypot(bx, by, bz):.9e} T")
    if args.geometry == "loop" and point[:2] == (0.0, 0.0):
        exact = MU_0 * args.current * args.radius**2 / (
            2.0 * (args.radius**2 + point[2]**2)**1.5
        )
        print(f"Exact on-axis Bz = {exact:.9e} T")
        print(f"Absolute Bz error = {abs(bz - exact):.3e} T")
    elif args.geometry == "straight":
        exact = (
            MU_0 * args.current * args.half_length
            / (2.0 * math.pi * args.distance * math.hypot(args.distance, args.half_length))
        )
        print(f"Exact finite-wire By = {exact:.9e} T")
        print(f"Absolute By error = {abs(by - exact):.3e} T")


if __name__ == "__main__":
    main()
