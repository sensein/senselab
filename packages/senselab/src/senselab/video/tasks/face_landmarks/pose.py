"""The pose of a head from the face mesh in a picture: a perspective fit of the canonical face to x and y.

Imports are stdlib and numpy. The canonical face is the one the Face Landmarker's bundle holds (`GEOMETRY_FILE`).
"""

from collections.abc import Iterator
from typing import NamedTuple

import numpy

POINTS = 468  # invariant: the points of the canonical face, the mesh's first ones; the irises follow them
GEOMETRY_FILE = "geometry_pipeline_metadata_landmarks.binarypb"
"""The canonical face and the weights of its points, inside the landmarker's bundle."""
_MORE = 128  # invariant: a protobuf varint byte from this value on has a next one
_VERTICES, _BASIS = 3, 2  # invariant: the field numbers of the vertex buffer and of a basis entry
_STEPS = 50  # invariant: a cap on the fit's steps, which settles in under ten
_SETTLED = 1e-10  # invariant: a step this small, in radians and cm, changes no angle that is shown
_FLAT = 1e-6  # invariant: points narrower than this in focal lengths, or than this times their length, are no face


class CanonicalFace(NamedTuple):
    """A face of standard size: `points`, `(468, 3)` in cm, x to the picture's right, y up, z out of the face."""

    points: numpy.ndarray
    weights: numpy.ndarray
    """The weight of each point in the fit; 0 leaves a point out."""


Pose = tuple[numpy.ndarray, numpy.ndarray]
"""A rotation `(3, 3)` of the canonical face and its translation `(3,)` in cm."""


def stub_face() -> CanonicalFace:
    """Return a made face for the fake stack: fixed points over a cap, all weighted."""
    rng = numpy.random.default_rng(0)
    across = rng.uniform(-1, 1, (POINTS, 2))
    depth = 5 * numpy.sqrt(numpy.clip(1 - (across**2).sum(axis=1) / 2, 0, None))
    return CanonicalFace(numpy.column_stack([across * (7, 9), depth]), numpy.ones(POINTS))


def _fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    """Yield the number and value of each field of a protobuf message."""
    at = 0

    def number() -> int:
        nonlocal at
        value = shift = 0
        while True:
            byte = data[at]
            at += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < _MORE:
                return value

    while at < len(data):
        key = number()
        if key & 7 == 0:
            yield key >> 3, number()
            continue
        size = {1: 8, 5: 4}.get(key & 7) or number()
        yield key >> 3, data[at : at + size]
        at += size


def canonical_face(metadata: bytes) -> CanonicalFace:
    """Return the canonical face of `metadata`, a `GeometryPipelineMetadata` message.

    Raises:
        ValueError: it does not hold `POINTS` points of five numbers, and weights for some of them.
    """
    buffer, weights = bytearray(), numpy.zeros(POINTS)
    for field, value in _fields(metadata):
        if field == 1 and isinstance(value, bytes):
            buffer += b"".join(v for f, v in _fields(value) if f == _VERTICES and isinstance(v, bytes))
        elif field == _BASIS and isinstance(value, bytes):
            held = dict(_fields(value))
            at, weight = held.get(1, 0), held.get(2)
            if isinstance(at, int) and isinstance(weight, bytes):
                weights[at] = numpy.frombuffer(weight, "<f4")[0]
    values = numpy.frombuffer(bytes(buffer), "<f4")
    if values.size != POINTS * 5 or not weights.any():
        raise ValueError(f"the model's bundle holds no canonical face of {POINTS} points in {GEOMETRY_FILE}")
    return CanonicalFace(values.reshape(POINTS, 5)[:, :3].astype(numpy.float64), weights)


def _turned(step: numpy.ndarray) -> numpy.ndarray:
    """Return the rotation by the length of `step`, in radians, about its direction."""
    angle = float(numpy.linalg.norm(step))
    if angle == 0:
        return numpy.eye(3)
    k = _cross(step / angle)
    out: numpy.ndarray = numpy.eye(3) + numpy.sin(angle) * k + (1 - numpy.cos(angle)) * k @ k
    return out


def _cross(v: numpy.ndarray) -> numpy.ndarray:
    """Return the matrix that crosses `v` with a vector."""
    return numpy.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _start(model: numpy.ndarray, seen: numpy.ndarray, weights: numpy.ndarray) -> Pose | None:
    """Return the rotation and translation of a camera without perspective, or None for points with no pose."""
    middle = weights @ seen
    root = numpy.sqrt(weights)[:, None]
    spread = numpy.linalg.svd((seen - middle) * root, compute_uv=False)
    if not (spread[0] > _FLAT and spread[1] > _FLAT * spread[0]):
        return None
    linear = numpy.linalg.lstsq(model * root, (seen - middle) * root, rcond=None)[0].T
    u, scales, vt = numpy.linalg.svd(linear, full_matrices=False)
    rows = u @ vt
    depth = 2 / scales.sum()
    return numpy.vstack([rows, numpy.cross(rows[0], rows[1])]), numpy.array([*(middle * depth), -depth])


def _fitted(model: numpy.ndarray, seen: numpy.ndarray, weights: numpy.ndarray) -> Pose | None:
    """Return the rotation and translation that put `model` on `seen` by Levenberg-Marquardt, or None."""
    start = _start(model, seen, weights)
    if start is None:
        return None
    rotation, shift = start

    def residual(turn: numpy.ndarray, at: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, float]:
        camera = model @ turn.T + at
        if not (camera[:, 2] < 0).all():
            return camera, camera[:, :2], numpy.inf
        off = camera[:, :2] / -camera[:, 2:] - seen
        return camera, off, float(weights @ (off**2).sum(axis=1))

    camera, off, cost = residual(rotation, shift)
    damping = 1e-3
    for _ in range(_STEPS):
        if not numpy.isfinite(cost):
            return None
        near = -1 / camera[:, 2]
        moved = numpy.zeros((len(model), 2, 3))
        moved[:, 0, 0] = moved[:, 1, 1] = near
        moved[:, :, 2] = camera[:, :2] * (near**2)[:, None]
        about = camera - shift
        turns = numpy.stack([-_cross(v) for v in about])
        jacobian = numpy.concatenate([moved @ turns, moved], axis=2)
        normal = numpy.einsum("m,mki,mkj->ij", weights, jacobian, jacobian)
        slope = numpy.einsum("m,mki,mk->i", weights, jacobian, off)
        step = -numpy.linalg.solve(normal + damping * numpy.diag(numpy.diag(normal)) + 1e-15 * numpy.eye(6), slope)
        turned, shifted = _turned(step[:3]) @ rotation, shift + step[3:]
        tried = residual(turned, shifted)
        if tried[2] < cost:
            rotation, shift, (camera, off, cost), damping = turned, shifted, tried, damping / 5
        else:
            damping *= 5
        if numpy.abs(step).max() < _SETTLED:
            break
    return rotation, shift


def fit_pose(points: numpy.ndarray, size: tuple[float, float], fov_deg: float, face: CanonicalFace) -> numpy.ndarray:
    """Return `pitch, yaw, roll` in degrees and `x, y, z` in cm of the head whose mesh is at `points`, or six NaN.

    `points`, `(468, 2)` or more, are in pixels of a picture of `size` (width, height), x right and y down, taken by a
    camera that spans `fov_deg` degrees from its top to its bottom. The angles are against the line from the face to
    the camera: pitch up, yaw to the person's right, roll to their right. The position is that of the canonical face's
    origin from the camera: x to the picture's right, y up, z negative in front.
    """
    used = numpy.flatnonzero(face.weights)
    weights = face.weights[used] / face.weights[used].sum()
    focal = size[1] / 2 / numpy.tan(numpy.radians(fov_deg) / 2)
    seen = (numpy.asarray(points, dtype=numpy.float64)[used, :2] - numpy.asarray(size) / 2) * (1, -1) / focal
    none = numpy.full(6, numpy.nan)
    if not numpy.isfinite(seen).all():
        return none
    middle = weights @ face.points[used]
    found = _fitted(face.points[used] - middle, seen, weights)
    if found is None:
        return none
    rotation, shift = found
    towards = shift / numpy.linalg.norm(shift)
    k = _cross(numpy.cross(towards, (0.0, 0.0, -1.0)))
    against = (numpy.eye(3) + k + k @ k / (1 - towards[2])) @ rotation
    pitch = numpy.arcsin(numpy.clip(against[1, 2], -1, 1))
    yaw = numpy.arctan2(-against[0, 2], against[2, 2])
    roll = numpy.arctan2(against[1, 0], against[1, 1])
    return numpy.array([*numpy.degrees([pitch, yaw, roll]), *(shift - rotation @ middle)])
