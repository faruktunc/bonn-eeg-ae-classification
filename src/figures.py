"""Makaledeki şekillerin A/E karşılıkları ve ek analiz şekilleri."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.decomposition import PCA

from src.data import FS
from src.evaluation import METHODS, PAPER_CONFUSION
from src.features import BANDS, COLUMNS, rhythms_fft

OUT = Path(__file__).resolve().parents[1] / "figures"
COLOR = {"A": "#257de0", "E": "#f47230"}
CLASS = {"A": "A (sağlıklı)", "E": "E (nöbet)"}
BAND_COLOR = dict(zip(BANDS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#1757ac"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.constrained_layout.use": True, "savefig.dpi": 200,
})


def _comma(value, _=None):
    """Türkçe ondalık virgülü."""
    return f"{value:g}".replace(".", ",").replace("-", "−")


def _save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def example_signals(a, e, a_name, e_name):
    """Makale Şekil 4: birer örnek kayıt."""
    t = np.arange(len(a)) / FS
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 3.8), sharex=True, sharey=True)
    for ax, x, c, name in zip(axes, (a, e), "AE", (a_name, e_name)):
        ax.plot(t, x, color=COLOR[c], lw=0.6)
        ax.set(title=f"{CLASS[c]}, {name}", ylabel="Genlik (µV)", xlim=(0, t[-1]))
    axes[1].set_xlabel("Zaman (s)")
    _save(fig, "01_ornek_sinyaller")


def rhythm_split(a, e, a_name, e_name):
    """Makale Şekil 5: sinyalin beş ritme ayrılması."""
    t = np.arange(len(a)) / FS
    fig, axes = plt.subplots(6, 2, figsize=(7.5, 7), sharex=True)
    for col, (x, c, name) in enumerate([(a, "A", a_name), (e, "E", e_name)]):
        rows = {"ham sinyal": x} | {f"{b} ({lo:g}–{hi:g} Hz)".replace(".", ","): r for (b, r), (lo, hi)
                                    in zip(rhythms_fft(x).items(), BANDS.values())}
        for ax, (label, r) in zip(axes[:, col], rows.items()):
            ax.plot(t, r, color=COLOR[c], lw=0.5)
            ax.set_title(label, fontsize=8.5, fontweight="normal")
            ax.set_xlim(0, t[-1])
        axes[0, col].set_title(f"{CLASS[c]}, {name}: ham sinyal", fontsize=9)
        axes[-1, col].set_xlabel("Zaman (s)")
    fig.supylabel("Genlik (µV), her panelin ölçeği farklıdır", fontsize=9, color=MUTED)
    _save(fig, "02_ritimlere_ayirma")


def spectrum_steps(a, e, a_name, e_name):
    """Makale Şekil 7a-d: sinyal, tam spektrum, yarım spektrum ve ritim bantları (çentik öncesi)."""
    freqs = np.fft.rfftfreq(len(a), 1 / FS)
    spectra = {c: np.abs(np.fft.fft(x)) / 1e4 for c, x in (("A", a), ("E", e))}
    half = {c: s[:len(freqs)] for c, s in spectra.items()}
    fig = plt.figure(figsize=(7.5, 6.6))
    grid = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(grid[0, 0])
    ax.plot(np.arange(len(a)), a, color=COLOR["A"], lw=0.5)
    ax.set(title=f"(a) Zaman alanı, {a_name}", xlabel="Örnek", ylabel="Genlik (µV)")
    ax = fig.add_subplot(grid[0, 1])
    ax.plot(spectra["A"], color=COLOR["A"], lw=0.5)
    ax.set(title="(b) FFT genliği, tüm katsayılar", xlabel="Katsayı", ylabel="|X| (×10⁴)")
    ax = fig.add_subplot(grid[1, 0])
    ax.plot(half["A"], color=COLOR["A"], lw=0.5)
    ax.set(title="(c) Katsayıların yarısı", xlabel="Katsayı", ylabel="|X| (×10⁴)")
    for position, c, title in [(grid[1, 1], "A", f"(d) Ritim bantları, {a_name}"),
                               (grid[2, :], "E", f"(e) Ritim bantları, {e_name}")]:
        ax = fig.add_subplot(position)
        ax.plot(freqs, half[c], color="#c2c2c2", lw=0.5)
        for band, (low, high) in BANDS.items():
            m = (freqs >= low) & (freqs < high)
            ax.plot(freqs[m], half[c][m], color=BAND_COLOR[band], lw=0.7, label=band)
        ax.set(title=title, xlabel="Frekans (Hz)", ylabel="|X| (×10⁴)", xlim=(0, FS / 2))
        legend = ax.legend(ncols=1 if c == "A" else 5, fontsize=8, loc="upper right")
        for line in legend.get_lines():
            line.set_linewidth(3)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    _save(fig, "03_spektrum_adimlari")


def pipeline_diagram():
    """Makale Şekil 6, 7f ve 8'in tek akış şemasında birleşimi."""
    fig, ax = plt.subplots(figsize=(7.5, 3.7))
    ax.set(xlim=(0, 100), ylim=(0, 50))
    ax.axis("off")

    def box(x, y, w, text, face="#f3f3f3", edge="#c2c2c2", h=11):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=face, ec=edge, lw=1))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=7.6)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     color=MUTED, lw=1, shrinkA=0, shrinkB=0))

    blue, green = ("#e8f1fc", "#84b9f3"), ("#e3f7f2", "#7fd6c2")
    box(0, 25, 15, "Bonn EEG\nA: 100 kayıt\nE: 100 kayıt\n4097 örnek", h=17)
    box(20, 38, 17, "FFT, bant seçimi\nve ters FFT", *blue)
    box(41, 38, 15, "5 ritim sinyali\n(zaman)", *blue)
    box(20, 12, 17, "50 Hz çentik\nfiltresi ve FFT", *green)
    box(41, 12, 15, "5 ritim bandı\n(FFT genliği)", *green)
    box(60, 38, 14, "Ritim başına\n6 özellik (30)", *blue)
    box(60, 12, 14, "Bant başına\n6 özellik (30)", *green)
    box(79, 25, 21, "KNN (K = 3, 5)\nHoldout, LOO,\nalt örnekleme, 5 katlı", h=15)
    ax.text(28.5, 46.5, "Zaman alanı", ha="center", fontweight="bold")
    ax.text(28.5, 2.5, "Frekans alanı", ha="center", fontweight="bold")
    ax.text(89.5, 13, "Doğruluk, duyarlılık,\nözgüllük, karışıklık matrisi", ha="center", va="center",
            fontsize=7.6, color=MUTED)
    for y in (38, 12):
        arrow(15, 25, 20, y)
        arrow(37, y, 41, y)
        arrow(56, y, 60, y)
        arrow(74, y, 79, 25)
    _save(fig, "04_islem_akisi")


def confusion_matrices(outputs):
    """Makale Şekil 9 (LOO, zaman) ve Şekil 10 (holdout, frekans), K = 5; makale değerleriyle yan yana."""
    panels = [("Zaman, Leave-one-out", "N. Melek (2024)", PAPER_CONFUSION["Zaman", "Leave-one-out"]),
              ("Zaman, Leave-one-out", "bu çalışma", outputs["Zaman", "Leave-one-out", 5]["cm"]),
              ("Frekans, Holdout", "N. Melek (2024)", PAPER_CONFUSION["Frekans", "Holdout"]),
              ("Frekans, Holdout", "bu çalışma", outputs["Frekans", "Holdout", 5]["cm"])]
    fig, axes = plt.subplots(1, 4, figsize=(7.5, 2.5))
    for ax, (setting, source, cm) in zip(axes, panels):
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap=BLUES, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n%{100 * rate[i, j]:.1f}".replace(".", ","), ha="center",
                        va="center", fontsize=9, color="white" if rate[i, j] > 0.5 else INK)
        ax.set_xticks([0, 1], ["A", "E"])
        ax.set_yticks([0, 1], ["A", "E"])
        ax.set_title(f"{setting}\n{source}", fontsize=8, loc="center")
        ax.set_xlabel("Tahmin")
        ax.grid(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Gerçek")
    _save(fig, "05_karisiklik_matrisleri")


def accuracy_comparison(table):
    """Makale Şekil 11-14: doğrulama yöntemine göre doğruluk."""
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 4.8), sharex=True, sharey=True)
    for ax, method in zip(axes.flat, METHODS):
        rows = table[table["Yöntem"] == method].sort_values(["Alan", "K"], ascending=[False, True])
        x = np.arange(4)
        ax.vlines(x, rows["Doğruluk"], rows["Doğruluk (makale)"], color="#c2c2c2", lw=1.5, zorder=1)
        ax.scatter(x, rows["Doğruluk (makale)"], s=95, facecolors="white", edgecolors=INK, lw=1.4,
                   label="N. Melek (2024)", zorder=2)
        ax.scatter(x, rows["Doğruluk"], s=28, color=COLOR["A"], label="Bu çalışma", zorder=3)
        ax.set_title(method)
        ax.set_xticks(x, [f"{d}\nK = {k}" for d, k in zip(rows["Alan"], rows["K"])])
        ax.set(ylim=(97.5, 100.4), xlim=(-0.5, 3.5))
        ax.yaxis.set_major_formatter(_comma)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Doğruluk (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=2)
    fig.supxlabel("Dikey eksen %97,5'ten başlar", fontsize=8, color=MUTED)
    _save(fig, "06_dogruluk_karsilastirmasi")


DOMAIN_STYLE = [("Zaman", COLOR["A"], "o"), ("Frekans", "#00b894", "s")]


def stability_and_k(learning, sweep):
    """Eğitim kaydı sayısının ve K değerinin doğruluğa etkisi."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 2.9))
    for domain, color, marker in DOMAIN_STYLE:
        t = learning[(learning["Alan"] == domain) & (learning["K"] == 3)]
        left.plot(range(len(t)), t["Doğruluk"], color=color, marker=marker, ms=5, lw=1.8, label=f"{domain} alanı")
        s = sweep[sweep["Alan"] == domain]
        right.plot(s["K"], s["Doğruluk"], color=color, marker=marker, ms=5, lw=1.8, label=f"{domain} alanı")
    left.set_xticks(range(len(t)), t["Eğitim kaydı"])
    left.set(title="Eğitim kaydı sayısı (K = 3)", xlabel="Eğitim kaydı", ylabel="Ortalama doğruluk (%)", ylim=(90, 100.5))
    right.set(title="K değeri", xlabel="K (komşu sayısı)", xticks=s["K"], ylim=(98.9, 100.05))
    for ax in (left, right):
        ax.yaxis.set_major_formatter(_comma)
    left.legend(loc="lower right")
    _save(fig, "11_egitim_kaydi_ve_k")


def rhythm_importance(table):
    """Ritimlerin tek tek katkısı (K = 5)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9), sharex=True, sharey=True)
    y = np.arange(len(BANDS))[::-1]
    for ax, domain in zip(axes, ["Zaman", "Frekans"]):
        t = table[(table["Alan"] == domain) & (table["K"] == 5)]
        only = t[t["Deney"] == "yalnız"].set_index("Ritim")["Doğruluk"][list(BANDS)]
        drop = t[t["Deney"] == "çıkarılmış"].set_index("Ritim")["Doğruluk"][list(BANDS)]
        base = t[t["Deney"] == "tüm ritimler"]["Doğruluk"].item()
        ax.axvline(base, color=MUTED, lw=1, ls="--", label="tüm ritimler")
        ax.scatter(drop, y, s=95, facecolors="white", edgecolors=COLOR["E"], lw=1.6, label="bu ritim çıkarılmış")
        ax.scatter(only, y, s=30, color=COLOR["A"], label="yalnız bu ritim", zorder=3)
        for value, yy in zip(only, y):
            ax.annotate(f"{value:.1f}".replace(".", ","), (value, yy), xytext=(0, 7), fontsize=8,
                        textcoords="offset points", ha="center",
                        bbox={"fc": "white", "ec": "none", "pad": 0})
        ax.set(title=f"{domain} alanı", xlabel="Doğruluk (%)", xlim=(85, 101), ylim=(-0.6, 4.6))
        ax.set_yticks(y, BANDS)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    _save(fig, "07_ritim_onemi")


def _rms(domains):
    X = domains["Zaman"]
    return {band: X[:, COLUMNS.index(f"{band}_rms")] for band in BANDS}


def rhythm_power(domains, y):
    """Ritimlerin etkin değerinin (RMS) sınıflara göre dağılımı."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, values in enumerate(_rms(domains).values()):
        for c, shift in (("A", -0.19), ("E", 0.19)):
            ax.boxplot(values[y == c], positions=[i + shift], widths=0.32, patch_artist=True,
                       boxprops={"facecolor": COLOR[c], "edgecolor": INK, "lw": 0.7},
                       medianprops={"color": "white", "lw": 1.6}, whiskerprops={"color": MUTED},
                       capprops={"color": MUTED}, flierprops={"marker": "o", "ms": 3, "mec": COLOR[c], "mew": 0.8})
    ax.set_yscale("log")
    ax.set_xticks(range(len(BANDS)), BANDS)
    ax.set_ylabel("RMS (µV, logaritmik)")
    ax.grid(axis="x", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=COLOR[c]) for c in "AE"], CLASS.values(),
              loc="lower left", bbox_to_anchor=(0, 1), ncols=2)
    _save(fig, "08_ritim_genligi_dagilimi")


def class_spectra(signals, y):
    """Sınıfların medyan güç spektrumu ve %10-90 aralığı."""
    freqs = np.fft.rfftfreq(signals.shape[1], 1 / FS)
    psd = 2 * np.abs(np.fft.rfft(signals - signals.mean(axis=1, keepdims=True)))**2 / (FS * signals.shape[1])
    edges = np.arange(0.5, 70.5, 0.5)  # 0,5 Hz genişliğinde kutularda ortalama
    bins = np.array([psd[:, (freqs >= lo) & (freqs < lo + 0.5)].mean(axis=1) for lo in edges])
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for c in "AE":
        low, mid, high = np.percentile(bins[:, y == c], [10, 50, 90], axis=1)
        ax.fill_between(edges + 0.25, low, high, color=COLOR[c], alpha=0.2, lw=0)
        ax.plot(edges + 0.25, mid, color=COLOR[c], lw=1.8, label=CLASS[c])
    ax.set_yscale("log")
    for band, (low, high) in BANDS.items():
        ax.axvline(high, color="#c2c2c2", lw=0.8)
        ax.text((low + high) / 2, 1.01, band, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8, color=MUTED)
    ax.set(xlabel="Frekans (Hz)", ylabel="Güç yoğunluğu (µV²/Hz)", xlim=(0.5, 70))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    _save(fig, "09_sinif_spektrumlari")


def pca_projection(domains, y, names, marked):
    """Özellik uzayının iki boyutlu izdüşümü (yalnızca görselleştirme)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))
    for ax, (domain, data) in zip(axes, domains.items()):
        pca = PCA(2)
        points = pca.fit_transform(data)
        for c in "AE":
            ax.scatter(*points[y == c].T, s=20, color=COLOR[c], edgecolors="white", lw=0.5, label=CLASS[c])
        for i, offset in zip(marked, [(-4, 62), (30, 40)]):
            ax.scatter(*points[i], s=80, facecolors="none", edgecolors=INK, lw=1.4)
            ax.annotate(names[i], points[i], xytext=offset, textcoords="offset points", fontsize=8,
                        bbox={"fc": "white", "ec": "none", "pad": 0.5}, zorder=5,
                        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8, "shrinkB": 5})
        v = 100 * pca.explained_variance_ratio_
        ax.set(title=f"{domain} alanı", xlabel=f"1. bileşen (%{v[0]:.0f})", ylabel=f"2. bileşen (%{v[1]:.0f})")
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=2)
    _save(fig, "13_pca")


def permutation(table, null):
    """Karışık etiketlerle elde edilen doğruluk dağılımı."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.7), sharey=True)
    for ax, (domain, scores) in zip(axes, null.items()):
        observed = table.set_index("Alan").loc[domain, "Gözlenen"]
        ax.hist(scores, bins=np.arange(30, 71, 2), color="#84b9f3", edgecolor="white")
        ax.axvline(observed, color=INK, lw=1.6)
        ax.annotate(f"gerçek etiketler\n%{observed:.1f}".replace(".", ","), (observed, 0.9), xytext=(-6, 0),
                    xycoords=("data", "axes fraction"), textcoords="offset points", ha="right", va="top", fontsize=8.5)
        ax.set(title=f"{domain} alanı", xlabel="Doğruluk (%)", xlim=(28, 102))
    axes[0].set_ylabel("Permütasyon sayısı")
    _save(fig, "10_permutasyon_testi")


def error_analysis(signals, y, names, domains, wrong):
    """Yanlış sınıflanan kaydın sinyali ve ritim genliğinin sınıflar içindeki yeri."""
    power = _rms(domains)
    total = np.sum([v**2 for v in power.values()], axis=0)
    typical = {c: np.flatnonzero(y == c)[np.argsort(total[y == c])[50]] for c in "AE"}
    i = wrong[0]
    t = np.arange(signals.shape[1]) / FS
    fig = plt.figure(figsize=(7.5, 6.2))
    grid = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 2])
    panels = [(typical["A"], COLOR["A"], "tipik A"), (i, INK, "düşük genlikli E"),
              (typical["E"], COLOR["E"], "tipik E")]
    first = None
    for row, (index, color, label) in enumerate(panels):
        ax = first = fig.add_subplot(grid[row], sharex=first, sharey=first)
        ax.plot(t, signals[index], color=color, lw=0.6)
        ax.set_title(f"{names[index]} ({label})", fontsize=9)
        ax.set(ylabel="µV", xlim=(0, t[-1]))
        ax.tick_params(labelbottom=row == 2)
    ax.set_xlabel("Zaman (s)")
    ax = fig.add_subplot(grid[3])
    rng = np.random.default_rng(0)
    for b, values in enumerate(power.values()):
        for c, shift in (("A", -0.15), ("E", 0.15)):
            ax.scatter(b + shift + rng.uniform(-0.1, 0.1, 100), values[y == c], s=9, color=COLOR[c],
                       alpha=0.55, lw=0, label=CLASS[c] if b == 0 else None)
        ax.scatter(b + 0.15, values[i], marker="D", s=48, color=INK, edgecolors="white", zorder=3,
                   label=names[i] if b == 0 else None)
    ax.set_yscale("log")
    ax.set_xticks(range(len(BANDS)), BANDS)
    ax.set_ylabel("RMS (µV)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1), markerscale=1.4)
    _save(fig, "12_hata_analizi")


def draw_all(signals, y, names, domains, tables, outputs, null, marked):
    """Bütün şekiller. marked: yanlış sınıflanabilen kayıtların sıra numaraları."""
    OUT.mkdir(exist_ok=True)
    pair = (signals[0], signals[100], names[0], names[100])  # her kümenin ilk kaydı
    example_signals(*pair)
    rhythm_split(*pair)
    spectrum_steps(*pair)
    pipeline_diagram()
    confusion_matrices(outputs)
    accuracy_comparison(tables["sonuclar"])
    rhythm_importance(tables["ritim_onemi"])
    rhythm_power(domains, y)
    class_spectra(signals, y)
    permutation(tables["permutasyon_testi"], null)
    stability_and_k(tables["az_veriyle_egitim"], tables["k_degeri"])
    error_analysis(signals, y, names, domains, marked)
    pca_projection(domains, y, names, marked)
