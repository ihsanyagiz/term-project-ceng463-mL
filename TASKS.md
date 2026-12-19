# Ortak Görev Dağılımı ve Yol Haritası (TASKS.md)

Bu dosya 3 kişilik ekibimizin (**ihsanyagiz**, **Arda Beri (300206011)**, **Efran Efe Akbuga (300206004)**) tüm kod, deney ve makale görevlerini adil ve paralel çalışmaya uygun biçimde takip etmesi için ortak panodur.

> **Not:** `Arda Beri (300206011)` ve `Efran Efe Akbuga (300206004)` GitHub kullanıcı adlarını/isimlerini belirlediğimizde bu tablodaki yer tutucuları güncelleyeceğiz.

## 1. Ekip Sorumluluk Özeti (Adil İş Yükü Dengesi)

| Üye | Ana Odak Alanı | Kod / Deney Görevleri | Makale Bölümleri |
|---|---|---|---|
| **ihsanyagiz** | Mimari, Özellik Önbellekleme, ProLIP & SigLIP | `G00`, `G02`, `G05`, `G07`, `G09` | Sec. 3 (Methodology), Sec. 5 (Ablation/Error Analysis), Final Entegrasyon |
| **Arda Beri (300206011)** | Veri Altyapısı, Zero-Shot & Linear Probe, Deney Motoru | `G01`, `G03`, `G06`, `G08` | Sec. 4 (Experimental Setup), Sec. 5 (Main Results & Stats), Sec. 6 (Conclusion) |
| **Efran Efe Akbuga (300206004)** | Adapter Yöntemleri, Grafikler & Tablolar, Literatür | `G04`, `G10`, `G11` | Sec. 1 (Introduction), Sec. 2 (Related Work + 15–30 doğrulanmış BibTeX), Abstract |

## 2. Paralel Akış ve Bağımlılık Diyagramı

```mermaid
flowchart LR
    G00["G00: Ortam & İskelet\n(ihsanyagiz)"] --> G01["G01: Veri & Few-Shot Split\n(Arda Beri (300206011))"]
    G00 --> G02["G02: CLIP/SigLIP Feature Cache\n(ihsanyagiz)"]
    G00 --> G11["G11: Literatür & BibTeX\n(Efran Efe Akbuga (300206004))"]

    G01 --> G03["G03: Zero-Shot & Linear Probe\n(Arda Beri (300206011))"]
    G02 --> G03
    G02 --> G04["G04: Tip-Adapter & CLIP-Adapter\n(Efran Efe Akbuga (300206004))"]
    G02 --> G05["G05: ProLIP & SigLIP Uyarlama\n(ihsanyagiz)"]

    G03 --> G06["G06: Ana Deney Koşucusu & İstatistik\n(Arda Beri (300206011))"]
    G04 --> G06
    G05 --> G06

    G05 --> G07["G07: Ablation, Lambda & Hata Analizi\n(ihsanyagiz)"]
    G06 --> G08["G08: Verimlilik & SigLIP Kıyaslama\n(Arda Beri (300206011))"]
    G06 --> G10["G10: Grafikler & LaTeX Tablolar\n(Efran Efe Akbuga (300206004))"]
    G07 --> G10

    G08 --> G09["G09: Makale & Overleaf Birleştirme\n(ihsanyagiz + Ekip)"]
    G10 --> G09
    G11 --> G09
```

## 3. Detaylı Görev Tablosu (Ortak Pano)

Durum etiketleri: `[ ] Yapılacak` · `[~] Devam Ediyor` · `[x] Tamamlandı`

| ID | Görev | Sorumlu | Dal (`branch`) | Bağımlılık | Durum |
|---|---|---|---|---|---|
| **G00** | Ortam kurulumu (`requirements.txt`, `configs/`, `src/utils/`, `pytest` iskeleti) | `ihsanyagiz` | `ozellik/g00-ortam-iskelet` | — | `[x]` |
| **G01** | Veri seti yükleyicileri (EuroSAT, DTD, Flowers102), seed'li 1/4/16-shot split ve prompt şablonları (`src/data/`) | `Arda Beri (300206011)` | `ozellik/g01-veri-altyapisi` | `G00` | `[x]` |
| **G02** | CLIP & SigLIP sarmalayıcı + pre/post-projection özellik önbellekleme (`src/models/`, `scripts/extract_features.py`) | `ihsanyagiz` | `ozellik/g02-ozellik-onbellek` | `G00` | `[x]` |
| **G03** | Zero-Shot ve Linear Probe yöntemleri + birim testleri (`src/methods/zero_shot.py`, `linear_probe.py`) | `Arda Beri (300206011)` | `ozellik/g03-zs-linear-probe` | `G01`, `G02` | `[x]` |
| **G04** | Tip-Adapter, Tip-Adapter-F ve CLIP-Adapter + birim testleri (`src/methods/tip_adapter.py`, `clip_adapter.py`) | `Efran Efe Akbuga (300206004)` | `ozellik/g04-adapter-yontemleri` | `G02` | `[x]` |
| **G05** | ProLIP uygulaması (proximity loss $\lambda\lVert W-W_0\rVert_F^2$) + SigLIP projeksiyon uyarlaması (`src/methods/prolip.py`) | `ihsanyagiz` | `ozellik/g05-prolip` | `G02` | `[x]` |
| **G06** | Ana deney motoru (`scripts/run_experiments.py`) + metrik & istatistiksel testler (`src/evaluation/`) — 3 veri seti × 3 shot × 3 seed | `Arda Beri (300206011)` | `ozellik/g06-ana-deneyler` | `G03`, `G04`, `G05` | `[x]` |
| **G07** | Ablation ($\lambda$ duyarlılığı, ceza terimi var/yok), confusion matrix & hata analizi (`scripts/run_ablations.py`) | `ihsanyagiz` | `ozellik/g07-ablation-hata` | `G05`, `G06` | `[x]` |
| **G08** | Hesaplama maliyeti (eğitim süresi, parametre sayısı, VRAM) + CLIP vs SigLIP + Patron protokolü (`PROTOCOL.md`, 5 seed, Holm/Wilcoxon, aşamalı Colab) | `Arda Beri (300206011)` | `ozellik/g08-patron-protokol` | `G06` | `[x]` |
| **G10** | Makale grafikleri (shot-accuracy eğrileri, $\lambda$ grafiği, confusion matrix, framework diyagramı) & LaTeX tablolar (`scripts/generate_plots.py`) | `Efran Efe Akbuga (300206004)` | `ozellik/g10-grafik-tablo` | `G06`, `G07` | `[x]` |
| **G11** | Literatür taraması: 15–30 **doğrulanmış** BibTeX kaydı (`paper/refs.bib`), karşılaştırmalı literatür tablosu, Sec. 1 & Sec. 2 taslağı | `Efran Efe Akbuga (300206004)` | `ozellik/g11-literatur-bibtex` | `G00` | `[x]` |
| **G09** | Colab T4 gerçek deneyleri + Springer LNCS (8–11 sayfa) makale (`paper/main.tex`) | `ihsanyagiz` + Ekip | `ozellik/g09-makale-final` | Tümü | `[x]` |
| **G12** | Canlı Demo uygulaması (`demo/app.py`) + 12 slaytlık Marp sunumu (`slides/presentation.md`) | `ihsanyagiz` + Ekip | `ozellik/g12-demo-sunum` | `G09` | `[x]` |

## 3.5. Teslim Öncesi Son Ekip Görevleri (Overleaf & Savunma)
Kod, 5-seed Colab deneyleri, grafikler, LNCS makale taslağı, canlı demo ve sunum slaytları `main` dalında tamamlandı. Teslim ve sunum öncesi son paylaşım:
- **`ihsanyagiz`:** Overleaf projesini açıp `aytugonan@gmail.com` ile düzenleme yetkisiyle paylaşmak, 8–11 sayfa PDF kontrolü, **Slayt 1–4 + Canlı Demo (`python demo/app.py`)**.
- **`Arda Beri (300206011)`:** Overleaf'te kendi adını/kurumunu ekleyip Sec. 4–5 (Experimental Setup & Main Results) son okumasını yapmak, **Slayt 5–8** sunumu.
- **`Efran Efe Akbuga (300206004)`:** Overleaf'te Sec. 1–2 & `refs.bib` son okumasını yapmak, **Slayt 9–12** sunumu ve slayt görsel son rötuşu.

## 4. Ekip İçi Git ve Çakışma Önleme Kuralları
1. **`main` dalına doğrudan commit atma.** Her görev kendi dalında (`ozellik/gXX-...` veya `duzeltme/...`) geliştirilir.
2. **Aynı dosyaya dokunma:** Her görev yalnızca kendi klasör/dosyasını düzenler (yukarıdaki tablo çakışmayacak şekilde bölünmüştür).
3. **Pull Request (PR):** Görevi bitiren kişi testleri (`pytest`) çalıştırıp PR açar; ekipten en az 1 kişi inceleyip onayladıktan sonra `main`'e merge edilir.
4. **Haftalık/Aşama Senkronizasyonu:** Bir görev bitince bu dosyadaki `[ ]` kutusu `[x]` yapılır ve herkes `git pull origin main` ile güncellenir.
5. **Veri Sızıntısı Yasak:** Hiperparametre seçimi (`C`, `lambda`, `lr`, `alpha`, `beta`) yalnızca validation split üzerinde yapılır; test split yalnızca nihai değerlendirme için kullanılır.
