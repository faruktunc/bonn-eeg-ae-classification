"""Ek analizler. Aksi belirtilmedikçe aynı 5 katlı bölmeler kullanılır."""

import numpy as np
import pandas as pd
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedShuffleSplit,
                                     permutation_test_score)

from src.evaluation import METHODS, SEED, evaluate, knn
from src.features import BANDS, COLUMNS, FEATURES

FIVE_FOLD = METHODS["5 katlı"]


def _row(X, y, k, **labels):
    accuracy, sensitivity, specificity = evaluate(X, y, knn(k), FIVE_FOLD)["mean"]
    return labels | {"K": k, "Doğruluk": accuracy, "Duyarlılık": sensitivity, "Özgüllük": specificity}


def stability(domains, y):
    """1000 rastgele %70/%30 bölme ve az sayıda kayıtla eğitim (100 yineleme)."""
    many = StratifiedShuffleSplit(n_splits=1000, test_size=0.30, random_state=SEED)
    splits, learning = [], []
    for domain, X in domains.items():
        for k in (3, 5):
            scores = evaluate(X, y, knn(k), many)["scores"][:, 0]
            splits.append({"Alan": domain, "K": k, "Ortalama": scores.mean(), "En düşük": scores.min(),
                           "Hatasız bölme (%)": 100 * np.mean(scores == 100)})
            for size in (10, 20, 40, 80):
                few = StratifiedShuffleSplit(n_splits=100, train_size=size, random_state=SEED)
                out = evaluate(X, y, knn(k), few)
                learning.append({"Alan": domain, "K": k, "Eğitim kaydı": size,
                                 "Doğruluk": out["mean"][0], "SS": out["sd"][0]})
    return pd.DataFrame(splits), pd.DataFrame(learning)


def rhythm_importance(domains, y):
    """Her ritim tek başına ve her ritim çıkarılarak sınıflandırma."""
    bands = np.repeat(list(BANDS), len(FEATURES))
    rows = []
    for domain, X in domains.items():
        for k in (3, 5):
            rows.append(_row(X, y, k, Alan=domain, Deney="tüm ritimler", Ritim="-"))
            for band in BANDS:
                rows.append(_row(X[:, bands == band], y, k, Alan=domain, Deney="yalnız", Ritim=band))
                rows.append(_row(X[:, bands != band], y, k, Alan=domain, Deney="çıkarılmış", Ritim=band))
    return pd.DataFrame(rows)


def feature_importance(domains, y):
    """Beş ritimden yalnızca tek bir özellik türü ve bu türün toplam uzaklıktaki payı."""
    kinds = np.tile(FEATURES, len(BANDS))
    rows = []
    for domain, X in domains.items():
        # Kayıt çiftleri arasındaki ortalama kare uzaklık, sütun varyanslarının toplamıyla orantılıdır.
        share = 100 * X.var(axis=0) / X.var(axis=0).sum()
        for kind in FEATURES:
            for k in (3, 5):
                rows.append(_row(X[:, kinds == kind], y, k, Alan=domain, Özellik=kind)
                            | {"Uzaklık payı (%)": share[kinds == kind].sum()})
    return pd.DataFrame(rows)


def single_feature_separation(domains, y):
    """Tek bir özelliğe konan tek eşikle ulaşılabilen en yüksek doğruluk (tüm veri, betimsel)."""
    rows = []
    for domain, X in domains.items():
        for name, x in zip(COLUMNS, X.T):
            agreement = np.mean((x > x[:, None]) == (y == "E"), axis=1)  # her satır bir eşik
            rows.append({"Alan": domain, "Özellik": name,
                         "En iyi eşik doğruluğu": 100 * max(agreement.max(), 1 - agreement.min()),
                         "A en büyük": x[y == "A"].max(), "E en küçük": x[y == "E"].min()})
    return pd.DataFrame(rows)


def k_sweep(domains, y):
    """K = 1, 3, ..., 15 için 10 yinelemeli 5 katlı doğrulama."""
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    rows = []
    for domain, X in domains.items():
        for k in range(1, 16, 2):
            out = evaluate(X, y, knn(k), splitter)
            rows.append({"Alan": domain, "K": k, "Doğruluk": out["mean"][0], "SS": out["sd"][0]})
    return pd.DataFrame(rows)


def permutation_test(domains, y, n=1000):
    """Etiketler rastgele karıştırıldığında ulaşılan doğruluk (K = 5). p = (b+1)/(n+1)."""
    rows, null = [], {}
    for domain, X in domains.items():
        observed, scores, p = permutation_test_score(knn(5), X, y, cv=FIVE_FOLD, n_permutations=n,
                                                     random_state=SEED, n_jobs=-1)
        null[domain] = 100 * scores
        rows.append({"Alan": domain, "Gözlenen": 100 * observed, "Karışık etiket ort.": 100 * scores.mean(),
                     "Karışık etiket en yüksek": 100 * scores.max(), "p": p})
    return pd.DataFrame(rows), null


def nearest_neighbours(domains, wrong, names):
    """Yanlış sınıflanabilen kayıtların en yakın beş komşusu."""
    rows = []
    for domain, X in domains.items():
        for i in wrong:
            distance = np.linalg.norm(X - X[i], axis=1)
            for rank, j in enumerate(np.argsort(distance)[1:6], 1):
                rows.append({"Alan": domain, "Kayıt": names[i], "Sıra": rank,
                             "Komşu": names[j], "Uzaklık": distance[j]})
    return pd.DataFrame(rows)
