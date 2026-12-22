# Veri

Ham EEG kayıtları bu depoda yer almaz. Çalıştırmadan önce indirilmelidir.

1. [Bonn Üniversitesi indirme sayfasını](https://ukbonn.de/epileptologie/arbeitsgruppen/ag-lehnertz-neurophysik/downloads) açın.
   Alternatif: [UPF, R. G. Andrzejak](https://www.upf.edu/web/ntsa/downloads).
2. **A kümesi** için `Z.zip`, **E kümesi** için `S.zip` dosyasını indirin.
3. Dosyaları aşağıdaki düzende açın:

```
data/
├── A/   Z001.txt … Z100.txt   (sağlıklı, gözler açık)
└── E/   S001.txt … S100.txt   (epilepsi, nöbet anı)
```

Her dosya tek kanallı bir kayıttır: 173,61 Hz örnekleme, 4097 örnek, yaklaşık 23,6 saniye.

Veriyi kullanırken şu yayına atıf yapılmalıdır:

> Andrzejak, R. G., Lehnertz, K., Mormann, F., Rieke, C., David, P., Elger, C. E. (2001).
> Indications of nonlinear deterministic and finite-dimensional structures in time series of
> brain electrical activity: Dependence on recording region and brain state.
> *Physical Review E*, 64, 061907.
