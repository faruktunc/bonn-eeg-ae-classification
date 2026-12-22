import numpy as np
import pytest

from src.data import DATA_DIR, FS, N_SAMPLES, load_ae
from src.evaluation import METHODS, confusion, metrics
from src.features import BANDS, COLUMNS, frequency_features, rhythms_fft, six_features, time_features

T = np.arange(N_SAMPLES) / FS


@pytest.mark.parametrize("band, hz", [("delta", 2), ("teta", 6), ("alfa", 10), ("beta", 20), ("gama", 40)])
def test_sine_lands_in_its_rhythm(band, hz):
    signal = np.sin(2 * np.pi * hz * T)
    for features in (time_features(signal), frequency_features(signal)):
        power = {b: features[COLUMNS.index(f"{b}_rms")] for b in BANDS}
        assert max(power, key=power.get) == band


def test_rhythms_add_up_to_band_limited_signal():
    signal = 3 + np.sin(2 * np.pi * 6 * T) + np.random.default_rng(0).normal(size=N_SAMPLES)
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(N_SAMPLES, 1 / FS)
    spectrum[(freqs < 0.1) | (freqs >= 70)] = 0
    np.testing.assert_allclose(sum(rhythms_fft(signal).values()), np.fft.irfft(spectrum, N_SAMPLES), atol=1e-12)


def test_six_features_match_hand_calculation():
    # x = 0, 0, 0, 4: ortalama 1, varyans 3, m3 = 6, m4 = 21, RMS 2; Sturges 3 kutu -> p = 3/4, 1/4
    expected = [1, np.sqrt(3), 6 / 3**1.5 / 3, 21 / 9 / 3, 2 - 0.75 * np.log2(3), 2]
    np.testing.assert_allclose(six_features(np.array([0.0, 0, 0, 4])), expected, atol=1e-9)


def test_train_and_test_never_overlap():
    y = np.array(["A"] * 100 + ["E"] * 100)
    for splitter in METHODS.values():
        for train, test in splitter.split(y.reshape(-1, 1), y):
            assert not set(train) & set(test)
            assert len(train) + len(test) == 200


def test_metrics_use_a_as_positive_class():
    cm = confusion(np.array(list("AAAAEEEE")), np.array(list("AAAEEEAA")))
    assert cm.tolist() == [[3, 1], [2, 2]]
    np.testing.assert_allclose(metrics(cm), [62.5, 75, 50])


@pytest.mark.skipif(not (DATA_DIR / "A").exists(), reason="ham veri indirilmemiş")
def test_dataset_shape():
    signals, y, names = load_ae()
    assert signals.shape == (200, 4097)
    assert (names[0], names[-1], y[0], y[-1]) == ("A/Z001", "E/S100", "A", "E")
