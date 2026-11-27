import math

from generator.generate_syn import border_check


def test_border_check_rejects_rotated_shape_crossing_image_edge() -> None:
    shape = {"x": 10, "y": 50, "w": 10, "h": 30, "rot": math.pi / 4}

    assert not border_check(shape, 100, 100)


def test_border_check_accepts_rotated_shape_inside_image_margin() -> None:
    shape = {"x": 20, "y": 50, "w": 10, "h": 30, "rot": math.pi / 4}

    assert border_check(shape, 100, 100)