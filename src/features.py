"""EEG ritimleri ve zaman/frekans alanı özellikleri (N. Melek 2024, Bölüm 3.2)."""

import numpy as np
from scipy.signal import filtfilt, iirnotch

from src.data import FS

BANDS = {"delta": (0.1, 4), "teta": (4, 8), "alfa": (8, 12), "beta": (12, 30), "gama": (30, 70)}
FEATURES = ["ortalama", "standart_sapma", "çarpıklık", "basıklık", "entropi", "rms"]
COLUMNS = [f"{band}_{feature}" for band in BANDS for feature in FEATURES]


def six_features(x):
    """Ritim başına altı özellik (makaledeki Denklem 1-6).

    Varyans ve güç, karekökleriyle (standart sapma ve RMS) kullanılır. Genliğin karesiyle büyüyen
    bu iki değer aksi hâlde KNN'in Öklid uzaklığını neredeyse tek başına belirler.
    """
    n = len(x)
    mean, var = x.mean(), x.var()
    z = (x - mean) / np.sqrt(var)
    skew, kurt = np.mean(z**3) / (n - 1), np.mean(z**4) / (n - 1)
    counts, _ = np.histogram(x, bins="sturges")
    p = counts[counts > 0] / n
    # Yuvarlama, teorik olarak sıfır olan değerlerdeki kayan nokta gürültüsünü (1e-15) temizler.
    return [round(mean, 9), np.sqrt(var), round(skew, 12), kurt, -np.sum(p * np.log2(p)), np.sqrt(np.mean(x**2))]


def band_masks(n):
    """rfft katsayılarından hangilerinin hangi ritme ait olduğunu verir."""
    freqs = np.fft.rfftfreq(n, 1 / FS)
    return {band: (freqs >= low) & (freqs < high) for band, (low, high) in BANDS.items()}


def rhythms_fft(signal):
    """Ritim dışındaki FFT katsayılarını sıfırlar, ters FFT ile zamana döner."""
    spectrum = np.fft.rfft(signal)
    return {band: np.fft.irfft(spectrum * mask, n=len(signal))
            for band, mask in band_masks(len(signal)).items()}


def notch_50hz(signal):
    """50 Hz şebeke gürültüsünü bastırır (Şekil 7f)."""
    return filtfilt(*iirnotch(50, Q=30, fs=FS), signal)


def time_features(signal):
    """Sinyal -> 5 ritim sinyali -> ritim başına 6 özellik = 30 özellik (Şekil 6)."""
    return np.concatenate([six_features(r) for r in rhythms_fft(signal).values()])


def frequency_features(signal):
    """Sinyal -> 50 Hz çentik -> FFT genliği -> bant başına 6 özellik = 30 özellik (Şekil 7)."""
    amplitude = np.abs(np.fft.rfft(notch_50hz(signal)))
    return np.concatenate([six_features(amplitude[m]) for m in band_masks(len(signal)).values()])


def feature_matrix(signals, extractor):
    return np.array([extractor(s) for s in signals])
