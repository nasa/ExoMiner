"""
Tests for the transit source location estimate in utils_centroid_preprocessing.py.

Run from the repository root with:
    python -m pytest src_preprocessing/lc_preprocessing/test_utils_centroid_preprocessing.py
"""

# 3rd party
import numpy as np
import pytest

# local
from src_preprocessing.lc_preprocessing.utils_centroid_preprocessing import (correct_centroid_using_transit_depth,
                                                                              compute_centroid_distance,
                                                                              DEGREETOARCSEC)

TARGET_RA = 290.0  # deg
OFFSET_ARCSEC = 5.0  # on-sky separation of the background eclipsing binary from the target
DEPTH_PPM = 1000.0  # observed transit depth


def _synthetic_centroids(target_dec, offset_ra_arcsec, offset_dec_arcsec, bkg_flux_ratio, n_cadences=10):
    """ Flux-weighted RA/Dec centroids for a target plus a background eclipsing binary (BEB) that causes the
    observed transit.

    :param target_dec: float, target declination in degrees
    :param offset_ra_arcsec: float, on-sky offset of the BEB along RA (i.e., Delta RA * cos(dec)), in arcsec
    :param offset_dec_arcsec: float, offset of the BEB along Dec, in arcsec
    :param bkg_flux_ratio: float, out-of-transit flux of the BEB relative to the target
    :param n_cadences: int, number of in-transit cadences

    :return: in-transit centroid RA and Dec arrays, out-of-transit centroid dict, BEB RA and Dec in degrees
    """

    bkg_ra = TARGET_RA + offset_ra_arcsec / DEGREETOARCSEC / np.cos(np.deg2rad(target_dec))
    bkg_dec = target_dec + offset_dec_arcsec / DEGREETOARCSEC

    total_flux_oot = 1 + bkg_flux_ratio
    flux_loss = DEPTH_PPM * 1e-6 * total_flux_oot  # flux lost by the BEB during the eclipse

    avg_centroid_oot = {'x': (TARGET_RA + bkg_flux_ratio * bkg_ra) / total_flux_oot,
                        'y': (target_dec + bkg_flux_ratio * bkg_dec) / total_flux_oot}

    total_flux_it = total_flux_oot - flux_loss
    centroid_x = (TARGET_RA + (bkg_flux_ratio - flux_loss) * bkg_ra) / total_flux_it * np.ones(n_cadences)
    centroid_y = (target_dec + (bkg_flux_ratio - flux_loss) * bkg_dec) / total_flux_it * np.ones(n_cadences)

    return centroid_x, centroid_y, avg_centroid_oot, bkg_ra, bkg_dec


@pytest.mark.parametrize('target_dec', [44.5, 66.6, -66.6, 80.0])
@pytest.mark.parametrize('bkg_flux_ratio', [0.0, 0.05])
@pytest.mark.parametrize('offset_ra_arcsec, offset_dec_arcsec', [(OFFSET_ARCSEC, 0.0), (0.0, OFFSET_ARCSEC),
                                                                 (3.0, 4.0)])
def test_transit_source_offset_in_ra_dec(target_dec, bkg_flux_ratio, offset_ra_arcsec, offset_dec_arcsec):
    """ The transit source location estimated from RA/Dec flux-weighted centroids should be the BEB position, and its
    angular distance to the target should be the on-sky separation, independently of the target declination. """

    centroid_x, centroid_y, avg_centroid_oot, bkg_ra, bkg_dec = _synthetic_centroids(target_dec,
                                                                                     offset_ra_arcsec,
                                                                                     offset_dec_arcsec,
                                                                                     bkg_flux_ratio)

    corrected_centroid = correct_centroid_using_transit_depth(centroid_x, centroid_y, DEPTH_PPM, avg_centroid_oot)

    np.testing.assert_allclose(corrected_centroid['x'], bkg_ra, rtol=0, atol=1e-4 / DEGREETOARCSEC)
    np.testing.assert_allclose(corrected_centroid['y'], bkg_dec, rtol=0, atol=1e-4 / DEGREETOARCSEC)

    delta_dec = np.cos(np.deg2rad(target_dec))  # same as config['delta_dec'] in preprocess.py
    centroid_dist = compute_centroid_distance(corrected_centroid, [TARGET_RA, target_dec], delta_dec) * DEGREETOARCSEC

    np.testing.assert_allclose(centroid_dist, np.hypot(offset_ra_arcsec, offset_dec_arcsec), rtol=0, atol=1e-3)
