"""Test the science-fibre match using synthetic Gaia spectra and sky data."""

from types import SimpleNamespace

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
import numpy as np
import pandas as pd
import pytest

from lvmdrp.functions import fluxCalMethod as method


@pytest.mark.parametrize(
    ("ra", "dec", "offsets", "accepted"),
    [
        (120.0, -70.0, [10.0], [0]),
        (359.999, 0.0, [10.0], [0]),
        (120.0, -70.0, [17.0], []),
        (120.0, -70.0, [3.0, 10.0], []),
    ],
)
def test_science_sensitivity_matches_spherical_offsets(
    monkeypatch, tmp_path, ra, dec, offsets, accepted
):
    center = SkyCoord(ra, dec, unit="deg")
    stars = center.directional_offset_by(90 * u.deg, np.asarray(offsets) * u.arcsec)
    gaia = pd.DataFrame(
        {"ra": stars.ra.deg, "dec": stars.dec.deg, "source_id": np.arange(len(offsets))}
    )
    wave = np.arange(4.0) + 5000
    spectra = np.ones((len(offsets), wave.size))
    fibers = Table(
        {"fiberid": [1, 975], "targettype": ["science", "sky"], "ra": [ra, ra], "dec": [dec, dec]}
    )
    rss = SimpleNamespace(
        _data=np.full((1, wave.size), 11.0),
        _wave=wave,
        _header={"EXPOSURE": 1, "EXPTIME": 1.0, "CCD": "b", "SCIAM": 1.0},
        _slitmap=fibers,
        _mask=np.zeros((1, wave.size), dtype=bool),
    )
    rss.eval_master_sky = lambda: SimpleNamespace(_data=np.ones_like(rss._data))
    rss.setHdrValue = lambda key, value, comment: rss._header.update({key: value})
    monkeypatch.setenv("LVMCORE_DIR", str(tmp_path))
    monkeypatch.setattr(method, "get_sky_mask_uves", lambda *args, **kwargs: np.zeros(wave.size, bool))
    monkeypatch.setattr(
        method.fluxcal, "get_xp_spectra_from_tile", lambda *args, **kwargs: (wave, spectra, gaia)
    )
    monkeypatch.setattr(
        method.fluxcal, "get_mean_sens_curves",
        lambda path: {"b": {"wavelength": wave, "sens": np.ones(wave.size)}},
    )
    monkeypatch.setattr(method.fluxcal, "interpolate_mask", lambda w, f, m, **kwargs: f)
    monkeypatch.setattr(method.fluxcal, "spec_to_LVM_flux", lambda c, w, f: np.mean(f))
    monkeypatch.setattr(method.fluxcal, "spec_to_LVM_mAB", lambda c, w, f: 0.0)

    _, result = method.science_sensitivity(rss, {}, 0.0, str(tmp_path))

    assert list(result) == [f"SCI{i + 1}SEN" for i in accepted]
    if accepted:
        # A 10-arcsecond separation applies the 0.15-mag aperture correction.
        np.testing.assert_allclose(result["SCI1SEN"].value, 10 ** (-0.4 * 0.15) / 10)
