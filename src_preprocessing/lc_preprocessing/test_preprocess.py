"""Regression tests for light curve preprocessing statistics."""

import numpy as np
import pytest

from src_preprocessing.lc_preprocessing.preprocess import create_example_stats


@pytest.mark.parametrize('se_ppm', [20, 40])
def test_transit_depth_uses_standard_error_at_minimum_in_transit_flux(se_ppm):
    time = np.arange(-2, 3)
    # The deepest dip is outside transit. The in-transit minimum is at t = 1.
    flux = np.array([0.998, 1.0, 0.9995, 0.999, 1.0])
    se = np.array([3, 5, 7, se_ppm, 9]) * 1e-6
    centroid = (time, np.zeros(5), np.zeros(5), 2)
    other_flux = (time, np.ones(5), np.full(5, 10e-6), 1)
    views = {
        'flux_local': (time, flux, se, 2),
        'flux_odd_local': other_flux,
        'flux_even_local': other_flux,
        'flux_weak_secondary_local': other_flux,
        'centroid_offset_distance_to_target_global': centroid,
        'centroid_offset_distance_to_target_local': centroid,
    }

    stats = create_example_stats(views, odd_even_flag='ok', t_min_transit=-1, t_max_transit=1,
                                 config={'num_bins_loc': 5, 'num_bins_glob': 5})

    assert stats['transit_depth_hat'] == pytest.approx(1000)
    assert stats['transit_depth_hat_se'] == pytest.approx(se_ppm)
