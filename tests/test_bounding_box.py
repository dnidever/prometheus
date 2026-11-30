import numpy as np
import pytest

from prometheus.ccddata import BoundingBox


def test_bounding_box_pixel_geometry():
    box = BoundingBox.from_float(-1.2, 3.2, 1.4, 7.2)

    assert box == BoundingBox(-1, 4, 1, 8)
    assert box.shape == (7, 5)
    assert box.center == (4, 1)
    assert box.extent == (-1.5, 3.5, 0.5, 7.5)
    assert box.get_overlap_slices((5, 6)) == (
        (slice(1, 5), slice(0, 4)), (slice(0, 4), slice(1, 5))
    )


def test_bounding_box_union_and_disjoint_intersection():
    left = BoundingBox(0, 3, 2, 4)
    right = BoundingBox(4, 6, 2, 5)

    assert left | right == BoundingBox(0, 6, 2, 5)
    assert left & right is None
    np.testing.assert_array_equal(np.asarray(left), [[0, 3], [2, 4]])
    with pytest.raises(TypeError):
        BoundingBox(0.5, 3, 2, 4)
