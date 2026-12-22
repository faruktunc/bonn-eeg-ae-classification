"""Bonn EEG veri setinin A ve E kümelerini okur."""

from pathlib import Path

import numpy as np

FS = 173.61        # örnekleme frekansı (Hz)
N_SAMPLES = 4097   # kayıt başına örnek
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_set(name):
    """Bir kümenin 100 kaydını (100, 4097) dizisi ve dosya adları olarak döndürür."""
    files = sorted(p for p in (DATA_DIR / name).glob("*") if p.suffix.lower() == ".txt")
    if len(files) != 100:
        raise FileNotFoundError(f"data/{name} içinde 100 kayıt bekleniyordu, {len(files)} bulundu. "
                                "Bkz. data/README.md")
    return np.array([np.loadtxt(f) for f in files]), [f"{name}/{f.stem}" for f in files]


def load_ae():
    """Sinyaller (200, 4097), etiketler ("A" veya "E") ve kayıt adları."""
    a, a_names = load_set("A")
    e, e_names = load_set("E")
    signals = np.vstack([a, e])
    assert signals.shape == (200, N_SAMPLES), signals.shape
    return signals, np.array(["A"] * 100 + ["E"] * 100), np.array(a_names + e_names)
