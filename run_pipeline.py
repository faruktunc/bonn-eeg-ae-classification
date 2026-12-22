"""Bonn EEG A/E sınıflandırması: bütün deneyleri çalıştırır, tabloları ve şekilleri üretir.

Kullanım: python run_pipeline.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import extra_analyses as extra
from src import figures
from src.data import load_ae
from src.evaluation import run_main
from src.features import COLUMNS, feature_matrix, frequency_features, time_features

RESULTS = Path(__file__).parent / "results"


def main():
    RESULTS.mkdir(exist_ok=True)

    print("1/4  Veri okunuyor ve özellikler çıkarılıyor")
    signals, y, names = load_ae()
    domains = {"Zaman": feature_matrix(signals, time_features),
               "Frekans": feature_matrix(signals, frequency_features)}
    for domain, filename in [("Zaman", "ozellikler_zaman"), ("Frekans", "ozellikler_frekans")]:
        table = pd.DataFrame(domains[domain], columns=COLUMNS)
        table.insert(0, "Kayıt", names)
        table.to_csv(RESULTS / f"{filename}.csv", index=False, float_format="%.8g")

    print("2/4  KNN sınıflandırma ve dört doğrulama yöntemi")
    tables = {}
    tables["sonuclar"], tables["hatali_kayitlar"], outputs = run_main(domains, y, names)
    print(tables["sonuclar"][["Alan", "Yöntem", "K", "Doğruluk", "Duyarlılık", "Özgüllük", "Doğruluk (makale)"]]
          .to_string(index=False, float_format="%.2f"))

    print("3/4  Ek analizler")
    errors = tables["hatali_kayitlar"].groupby("Kayıt")["Hata"].sum().sort_values(ascending=False)
    marked = [int(np.flatnonzero(names == name)[0]) for name in errors.index]
    tables["bin_bolme"], tables["az_veriyle_egitim"] = extra.stability(domains, y)
    tables["ritim_onemi"] = extra.rhythm_importance(domains, y)
    tables["ozellik_onemi"] = extra.feature_importance(domains, y)
    tables["tek_ozellik_ayrimi"] = extra.single_feature_separation(domains, y)
    tables["k_degeri"] = extra.k_sweep(domains, y)
    tables["permutasyon_testi"], null = extra.permutation_test(domains, y)
    tables["hatali_kayit_komsulari"] = extra.nearest_neighbours(domains, marked, names)
    for name, table in tables.items():
        decimals = {"tek_ozellik_ayrimi": "%.8g", "permutasyon_testi": "%.4f"}.get(name, "%.2f")
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format=decimals)

    print("4/4  Şekiller")
    figures.draw_all(signals, y, names, domains, tables, outputs, null, marked)
    print("Bitti: results/ ve figures/")


if __name__ == "__main__":
    main()
