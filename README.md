# Epilepsi EEG Sınıflandırması: Bonn Veri Setinde A ve E Kümeleri

Bu depo, aşağıdaki makalenin yöntemini Bonn EEG veri setinin **A (sağlıklı, gözler açık)** ve **E (nöbet anı)** kümelerine uygular.

> N. Melek, "The Importance of Rhythm Activity in Epilepsy EEG Signal Classification (An Educational Article)", *Sakarya University Journal of Computer and Information Sciences*, 7(2), 138–155, 2024. [doi.org/10.35377/saucis...1436915](https://doi.org/10.35377/saucis...1436915)

## Yöntem

![İşlem akışı](figures/04_islem_akisi.png)

1. **Ritimlere ayırma:** delta (0,1–4 Hz), teta (4–8), alfa (8–12), beta (12–30), gama (30–70).
2. **Özellik çıkarımı:** Zaman ve frekans alanında ritim başına ortalama, standart sapma, çarpıklık, basıklık, entropi ve etkin değer (RMS); 5 × 6 = 30 özellik. Makaledeki varyans ve güç, KNN uzaklığına daha uygun olan karekökleriyle kullanılır.
3. **Sınıflandırma:** KNN, Öklid uzaklığı, K = 3 ve K = 5.
4. **Değerlendirme:** Holdout, leave-one-out, rastgele alt örnekleme ve 5 katlı doğrulama; doğruluk, duyarlılık, özgüllük ve karışıklık matrisi.

## Sonuçlar

Doğruluk (%), K = 3 / K = 5:

| Alan | Doğrulama | N. Melek (2024) | Bu çalışma |
|:--|:--|--:|--:|
| Zaman | Holdout | 98,34 / 98,34 | **100 / 100** |
| Zaman | Leave-one-out | 100 / 100 | **100 / 100** |
| Zaman | Rastgele alt örnekleme | 100 / 99,98 | **99,93 / 99,90** |
| Zaman | 5 katlı | 99,50 / 99,50 | **100 / 100** |
| Frekans | Holdout | 98,34 / 98,34 | **100 / 100** |
| Frekans | Leave-one-out | 99,50 / 99,50 | **100 / 100** |
| Frekans | Rastgele alt örnekleme | 99,50 / 99,43 | **100 / 99,98** |
| Frekans | 5 katlı | 99,50 / 99,50 | **100 / 100** |

![Doğruluk karşılaştırması](figures/06_dogruluk_karsilastirmasi.png)

En ayırt edici ritim **teta**dır: tek başına %99,50 doğruluk verir.

![Ritimlerin katkısı](figures/07_ritim_onemi.png)

## Çalıştırma

Python 3.12 veya üzeri gerekir. Önce veriyi [data/README.md](data/README.md) içindeki adımlarla indirin.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py           # bütün tablolar ve şekiller, yaklaşık 30 saniye
python -m pytest                 # testler
```

## Dosyalar

| Yol | İçerik |
|:--|:--|
| `run_pipeline.py` | Bütün adımları sırayla çalıştırır |
| `src/data.py` | Kayıtları okur |
| `src/features.py` | Ritimlere ayırma, özellik çıkarımı |
| `src/evaluation.py` | KNN, dört doğrulama yöntemi ve başarı ölçütleri |
| `src/extra_analyses.py` | Ritim ve özellik önemi, eğitim verisi, K değeri, permütasyon testi |
| `src/figures.py` | Şekiller |
| `results/`, `figures/` | Sonuç tabloları ve şekiller |

## Veri kaynağı

Andrzejak ve ark. (2001), *Physical Review E*, 64, 061907. Ham kayıtlar bu depoda yer almaz.
