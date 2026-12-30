"""`face_landmarks.pose`: a head's angles against the line from the face to the camera, from the mesh in the picture."""

import numpy
import pytest
from senselab.video.tasks.face_landmarks import pose

logic = pytest.mark.logic
SIZE = (1280, 720)
FACE = pose.stub_face()


def _turn(axis: int, degrees: float) -> numpy.ndarray:
    a = numpy.radians(degrees)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    out = numpy.eye(3)
    out[i, i] = out[j, j] = numpy.cos(a)
    out[i, j], out[j, i] = -numpy.sin(a), numpy.sin(a)
    return out


def _least(d: numpy.ndarray) -> numpy.ndarray:
    """The least turn that takes the unit vector `d` to (0, 0, -1)."""
    v = numpy.cross(d, (0.0, 0.0, -1.0))
    k = numpy.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    out: numpy.ndarray = numpy.eye(3) + k + k @ k / (1 - d[2])
    return out


def _seen(
    angles: tuple[float, float, float], place: tuple[float, float], fov: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The picture's points and the head's position of a head at `place` degrees off the middle, turned as named.

    The angles are against the line from the face's middle (of the weighted points) to the camera.
    """
    (pitch, yaw, roll), (across, up), far = angles, numpy.radians(place), 50.0
    middle = far * numpy.array([numpy.sin(across) * numpy.cos(up), numpy.sin(up), -numpy.cos(across) * numpy.cos(up)])
    against = _turn(1, -yaw) @ _turn(0, -pitch) @ _turn(2, roll)
    turned = _least(middle / numpy.linalg.norm(middle)).T @ against
    weights = FACE.weights / FACE.weights.sum()
    origin = middle - turned @ (weights @ FACE.points)
    camera = FACE.points @ turned.T + origin
    focal = max(SIZE) / 2 / numpy.tan(numpy.radians(fov) / 2)
    flat = camera[:, :2] / -camera[:, 2:] * focal
    return flat * (1, -1) + numpy.array(SIZE) / 2, origin


@logic
@pytest.mark.parametrize("place", [(0.0, 0.0), (35.0, 0.0), (-20.0, 15.0), (25.0, -12.0)])
@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (10.0, -25.0, 5.0), (-20.0, 40.0, -30.0)])
def test_the_angles_are_those_against_the_line_to_the_camera(
    place: tuple[float, float], angles: tuple[float, float, float]
) -> None:
    """A head turned the same way against that line has the same angles wherever it is, and its position is found."""
    points, origin = _seen(angles, place, 63.0)
    found = pose.fit_pose(points, SIZE, 63.0, FACE)
    assert found[:3] == pytest.approx(angles, abs=0.01)
    assert found[3:] == pytest.approx(origin, rel=1e-3)


@logic
def test_the_field_of_view_is_the_one_given() -> None:
    """A picture made with 90 degrees gives the angles with 90, and not with 63."""
    points, _ = _seen((0.0, 0.0, 0.0), (35.0, 0.0), 90.0)
    assert pose.fit_pose(points, SIZE, 90.0, FACE)[:3] == pytest.approx((0, 0, 0), abs=0.01)
    assert abs(pose.fit_pose(points, SIZE, 63.0, FACE)[1]) > 1


@logic
def test_the_field_of_view_is_along_the_longer_side_of_the_picture() -> None:
    """One camera held upright or across has one focal length: the same face gives the same pose in both."""
    points, _ = _seen((10.0, -25.0, 5.0), (0.0, 0.0), 63.0)
    upright = pose.fit_pose(points - numpy.array(SIZE) / 2 + numpy.array(SIZE[::-1]) / 2, SIZE[::-1], 63.0, FACE)
    assert upright == pytest.approx(pose.fit_pose(points, SIZE, 63.0, FACE))


@logic
@pytest.mark.parametrize("points", [numpy.full((468, 2), 5.0), numpy.full((468, 2), numpy.nan)])
def test_points_that_fit_no_head_give_no_value(points: numpy.ndarray) -> None:
    """One point, or missing ones, is no pose: NaN, never 0."""
    assert numpy.isnan(pose.fit_pose(points, SIZE, 63.0, FACE)).all()


def _field(number: int, payload: bytes) -> bytes:
    size, length = len(payload), bytearray()
    while size > 127:
        length.append(size & 127 | 128)
        size >>= 7
    return bytes([number << 3 | 2]) + bytes([*length, size]) + payload


@logic
def test_the_canonical_face_is_read_from_the_bundles_metadata() -> None:
    """The mesh's vertex buffer holds x, y, z, u, v of each point; the basis holds the fitted points' weights."""
    vertices = numpy.arange(468 * 5, dtype="<f4").reshape(468, 5)
    mesh = b"".join(bytes([3 << 3 | 5]) + v.tobytes() for v in vertices.ravel())
    basis = b"".join(
        _field(2, bytes([1 << 3, at, 2 << 3 | 5]) + numpy.float32(w).tobytes()) for at, w in ((4, 0.5), (33, 0.25))
    )
    face = pose.canonical_face(_field(1, mesh) + basis)
    assert face.points == pytest.approx(vertices[:, :3])
    assert face.weights.nonzero()[0].tolist() == [4, 33] and face.weights[[4, 33]].tolist() == [0.5, 0.25]
    with pytest.raises(ValueError, match="canonical face"):
        pose.canonical_face(_field(1, mesh[:50]))
