"""Cross-checks against MNE (run where MNE is installed): filter design and application."""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epigraph.data.filtering import design_bandpass, apply_zero_phase

try:
    import mne
except ImportError:  # pragma: no cover
    mne = None


@unittest.skipIf(mne is None, "MNE not installed")
class TestAgainstMNE(unittest.TestCase):
    def test_coefficients(self):
        h_mne = mne.filter.create_filter(None, 256.0, 0.5, 40.0, method="fir", fir_design="firwin",
                                         phase="zero", verbose=False)
        h = design_bandpass(256.0, 0.5, 40.0)
        self.assertEqual(h.size, h_mne.size)
        np.testing.assert_allclose(h, h_mne, atol=1e-12)

    def test_filtered_signal(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((3, 256 * 120)) * 50
        y_mne = mne.filter.filter_data(x, 256.0, 0.5, 40.0, method="fir", fir_design="firwin",
                                       phase="zero", verbose=False)
        y = apply_zero_phase(x, design_bandpass(256.0, 0.5, 40.0))
        np.testing.assert_allclose(y, y_mne, atol=1e-8 * np.abs(y_mne).max())


if __name__ == "__main__":
    unittest.main(verbosity=2)
