"""KNN sınıflandırma, dört doğrulama yöntemi ve başarı ölçütleri."""

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier

SEED = 42
METHODS = {
    "Holdout": StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED),
    "Leave-one-out": LeaveOneOut(),
    "Rastgele alt örnekleme": StratifiedShuffleSplit(n_splits=100, test_size=0.30, random_state=SEED),
    "5 katlı": StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
}

# N. Melek (2024), Tablo 3-6, A/E sütunu: doğruluk, duyarlılık, özgüllük (%).
# Yalnızca karşılaştırmada kullanılır.
PAPER = {
    ("Zaman", 3): {"Holdout": (98.34, 100, 96.67), "Leave-one-out": (100, 100, 100),
                   "Rastgele alt örnekleme": (100, 100, 100), "5 katlı": (99.5, 100, 99)},
    ("Zaman", 5): {"Holdout": (98.34, 100, 96.67), "Leave-one-out": (100, 100, 100),
                   "Rastgele alt örnekleme": (99.98, 100, 99.97), "5 katlı": (99.5, 100, 99)},
    ("Frekans", 3): {"Holdout": (98.34, 100, 96.67), "Leave-one-out": (99.5, 100, 99),
                     "Rastgele alt örnekleme": (99.5, 100, 99), "5 katlı": (99.5, 100, 99)},
    ("Frekans", 5): {"Holdout": (98.34, 100, 96.67), "Leave-one-out": (99.5, 100, 99),
                     "Rastgele alt örnekleme": (99.43, 100, 98.87), "5 katlı": (99.5, 100, 99)},
}


# Makale Şekil 9 ve 10, A/E, K = 5: satırlar gerçek, sütunlar tahmin edilen sınıf [A, E].
PAPER_CONFUSION = {("Zaman", "Leave-one-out"): np.array([[100, 0], [0, 100]]),
                   ("Frekans", "Holdout"): np.array([[30, 0], [1, 29]])}


def knn(k):
    """Öklid uzaklığı (Denklem 7) ve eşit oy ağırlığıyla KNN."""
    return KNeighborsClassifier(n_neighbors=k, metric="euclidean")


def confusion(actual, predicted):
    """[[TP, FN], [FP, TN]]; makaledeki gibi ilk sınıf (A) pozitiftir."""
    return np.array([[np.sum((actual == a) & (predicted == p)) for p in "AE"] for a in "AE"])


def metrics(cm):
    """Doğruluk, duyarlılık ve özgüllük, yüzde olarak (Denklem 8-10)."""
    (tp, fn), (fp, tn) = cm
    return 100 * np.array([(tp + tn) / cm.sum(), tp / (tp + fn), tn / (tn + fp)])


def evaluate(X, y, model, splitter):
    """Modeli her bölmede eğitip test eder; ölçütleri bölmeler üzerinden ortalar.

    LOO'da her testte tek kayıt olduğu için ölçütler birleştirilmiş tahminlerden hesaplanır.
    """
    matrices, tested, wrong = [], np.zeros(len(y), int), np.zeros(len(y), int)
    for train, test in splitter.split(X, y):
        predicted = model.fit(X[train], y[train]).predict(X[test])
        matrices.append(confusion(y[test], predicted))
        tested[test] += 1
        wrong[test] += predicted != y[test]
    total = np.sum(matrices, axis=0)
    pooled = isinstance(splitter, LeaveOneOut)
    scores = np.array([metrics(total)] if pooled else [metrics(cm) for cm in matrices])
    return {"mean": scores.mean(axis=0), "sd": scores.std(axis=0, ddof=1) if len(scores) > 1 else None,
            "scores": scores, "cm": total, "tested": tested, "wrong": wrong}


def run_main(domains, y, names):
    """2 alan x 4 yöntem x 2 K; sonuç tablosu, hatalı kayıtlar ve ham çıktılar."""
    rows, errors, outputs = [], [], {}
    for domain, X in domains.items():
        for method, splitter in METHODS.items():
            for k in (3, 5):
                out = outputs[domain, method, k] = evaluate(X, y, knn(k), splitter)
                paper = PAPER[domain, k][method]
                row = {"Alan": domain, "Yöntem": method, "K": k}
                for i, name in enumerate(["Doğruluk", "Duyarlılık", "Özgüllük"]):
                    row |= {name: out["mean"][i], f"{name} (makale)": paper[i],
                            f"{name} farkı": out["mean"][i] - paper[i]}
                row["Doğruluk SS"] = np.nan if out["sd"] is None else out["sd"][0]
                row |= dict(zip(["TP", "FN", "FP", "TN"], out["cm"].ravel()))
                rows.append(row)
                for i in np.flatnonzero(out["wrong"]):
                    errors.append({"Alan": domain, "Yöntem": method, "K": k, "Kayıt": names[i],
                                   "Test edilme": out["tested"][i], "Hata": out["wrong"][i]})
    return pd.DataFrame(rows), pd.DataFrame(errors), outputs
