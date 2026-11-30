from astropy.table import Table
import numpy as np
import pytest

from prometheus.groupstars import DAOGroup


def test_dao_group_connects_transitive_neighbors_in_input_order():
    stars = Table({'x_0': [10., 0., 2., 1., 11.], 'y_0': np.zeros(5)})

    grouped = DAOGroup(1.5)(stars)

    np.testing.assert_array_equal(grouped['group_id'], [1, 2, 2, 2, 1])
    np.testing.assert_array_equal(grouped['id'], np.arange(1, 6))
    assert 'id' not in stars.colnames


@pytest.mark.parametrize('separation, expected', [(1., [1, 1, 2, 3]), (0., [1, 2, 3, 4])])
def test_dao_group_strict_radius_and_invalid_positions(separation, expected):
    stars = Table({'x_0': [0., 0., 1., np.nan], 'y_0': np.zeros(4)})
    np.testing.assert_array_equal(DAOGroup(separation)(stars)['group_id'], expected)


def test_dao_group_handles_empty_catalog_and_checks_ids():
    empty = Table(names=['x_0', 'y_0'], dtype=[float, float])
    assert len(DAOGroup(1.)(empty)['group_id']) == 0

    stars = Table({'id': [2], 'x_0': [0.], 'y_0': [0.]})
    with pytest.raises(ValueError, match='sequence starting from 1'):
        DAOGroup(1.)(stars)
