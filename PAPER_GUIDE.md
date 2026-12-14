# Makale Yazım Rehberi (PAPER_GUIDE.md — Springer LNCS)

Bu dosya, CENG 463 ders hocasının paylaştığı araştırma makalesi yönergesinin hızlı kontrol listesidir.

## 1. Zorunlu Format ve Teslim Kuralları
- **Format:** Springer Lecture Notes in Computer Science (LNCS) — LaTeX, **Overleaf** zorunlu.
  - Şablon: https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj
- **Overleaf Paylaşımı:** Başlangıçtan itibaren `aytugonan@gmail.com` adresine **düzenleme (edit) yetkisiyle** paylaşılmalı.
- **Sayfa Limiti:** Şekiller, tablolar ve kaynakça dahil **8–11 sayfa** (kesin sınır).
- **Dil:** Akademik, nesnel, resmi İngilizce.
- **Teslim Paketi:** Derlenmiş PDF + tüm LaTeX kaynakları + `refs.bib` + şekiller/tablolar + çalışan tam kod tabanı + `README.md` + **sunum (presentation) ve canlı demo (live demo)**.
- **Akademik Dürüstlük:**
  - Tüm sayılar, grafikler ve istatistiksel testler gerçek deneylerden gelmeli.
  - Tüm BibTeX kaynakları (15–30 adet) **gerçek ve doğrulanmış** olmalı (yazar, başlık, konferans/dergi, yıl, DOI/arXiv).
  - Üretken yapay zekâ araçlarının kullanımı şeffaf biçimde beyan edilmeli (Declarations bölümünde).

## 2. Zorunlu Bölüm Yapısı ve Önerilen Uzunluklar

| Bölüm | Önerilen Uzunluk | İçerik Özeti |
|---|---|---|
| Title, Abstract, Keywords | 0.5 sayfa | 150–250 kelime özet (deneyler bittikten sonra yazılır), 4–6 anahtar kelime |
| 1. Introduction | 1–1.5 sayfa | Bağlam, mevcut yaklaşımlar, araştırma boşluğu, önerilen çalışma, katkılar, makale düzeni |
| 2. Related Work | 1–1.5 sayfa | Tematik alt başlıklar (VLM'ler, Prompt Tuning, Adapters, Linear Probe/ProLIP) + **karşılaştırmalı literatür tablosu** |
| 3. Proposed Methodology | 1.5–2 sayfa | Formal problem tanımı, genel framework diyagramı, her yöntemin matematiksel formülü, pseudocode, tasarım gerekçeleri |
| 4. Experimental Setup | 1–1.5 sayfa | Açık RQ1–RQ5, veri seti özet tablosu, baseline'lar, metrikler, donanım/seed/hiperparametre detayları, data-leakage önlemi |
| 5. Results and Discussion | 2–2.5 sayfa | Ana tablo (mean $\pm$ std), derin yorum, ablation ($\lambda$ & ceza terimi), hiperparametre duyarlılığı, CLIP vs SigLIP, istatistiksel test, verimlilik, hata analizi (confusion matrix), sınırlamalar |
| 6. Conclusion and Future Work | 0.5 sayfa | Sentez, ana bulgular, somut gelecek çalışmalar |
| Declarations & References | 1–1.5 sayfa | AI kullanım beyanı, katkı beyanı, 15–30 doğrulanmış BibTeX kaydı (LNCS stili) |

## 3. Araştırma Soruları (Taslak)
- **RQ1:** 1, 4 ve 16 shot rejimlerinde Zero-Shot, Linear Probe, Tip-Adapter(-F), CLIP-Adapter ve ProLIP EuroSAT, DTD ve Flowers102'de nasıl sıralanır?
- **RQ2:** ProLIP'teki yakınlık düzenlileştirme teriminin ($\lambda \lVert W - W_0 \rVert_F^2$) performansa ve aşırı öğrenmeye katkısı nedir (ablation)?
- **RQ3:** Yöntemler temel hiperparametrelere ($\lambda$, öğrenme oranı, cache ağırlıkları) ne kadar duyarlıdır?
- **RQ4:** Bulgular CLIP ViT-B/16 ile SigLIP ViT-B/16 omurgaları arasında ne ölçüde tutarlıdır?
- **RQ5:** Her yöntemin eğitilebilir parametre sayısı, eğitim süresi ve çıkarım maliyeti açısından doğruluk–verimlilik dengesi nasıldır?
