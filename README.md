# Görünmez Görüntü Filigranlamada Kenar Bilgisine Dayalı Uyarlanabilir Güç Kontrolü ve Dayanıklılık Analizi
### Edge-Guided Adaptive Strength Control in Invisible Image Watermarking and Robustness Analysis

**Ders / Course:** YZM209 – Sayısal Görüntü İşleme / Digital Image Processing (2026–2027 Güz)  
**Öğrenci / Student:** İlayda Akkaş (251478067)

---

## 🇹🇷 Türkçe Özet

### Proje Özeti
Bu proje, renkli görüntülerin parlaklık (`Y`) kanalına gözle görülmeyen 32–64 bitlik bir mesaj gömen ve orijinal görüntüye ihtiyaç duymadan (**kör okuma**) geri çıkaran uzamsal alan filigranlama sistemidir. Sabit güçlü gömme (H1) ile **Sobel ve Canny kenar haritalarına dayalı uyarlanabilir güç kontrolü (H2)** aynı PSNR seviyelerinde karşılaştırılmış; sistem 11 farklı görüntü işleme saldırısı (H3) ve **WhatsApp** standart fotoğraf iletimi (H4) altında test edilmiştir.

### Dosya Yapısı
* `filigran.py` — Sabit güçlü gömme, 3×3 yüksek geçiren filtre + korelasyon tabanlı kör okuma, MSE/PSNR/BER metrikleri
* `filigran_h2.py` — Sobel ve Canny kenar haritası çıkarımı, uyarlanabilir güç haritası ve hedef PSNR eşitleme fonksiyonları
* `deney_h1.py` — H1 sabit güç deney betiği (32 ve 64 bit)
* `deney_h2.py` — H2 aynı PSNR düzeyinde sabit vs. uyarlanabilir güç karşılaştırma betiği
* `deney_h3.py` — H3 kapsamlı saldırı testleri (JPEG, Gauss gürültüsü, bulanıklaştırma, gama, histogram eşitleme) ve grafik üretimi
* `deney_h4.py` — H4 gerçek mesajlaşma uygulaması (WhatsApp) gönderim ve okuma test betiği
* `resimlerim/` — Deneylerde kullanılan 10 farklı sahne türündeki test görüntüsü
* `ciktilar/` — Tüm deneylere ait CSV sonuç tabloları, güç haritaları ve BER karşılaştırma grafikleri

### Temel Bulgular
* **Uyarlanabilir Güç Avantajı (H2):** 40–48 dB sabit PSNR düzeylerinde ortalama BER sabit güçte **%1,59** iken Sobel ile **%0,81**'e, Canny ile **%0,79**'a düşürüldü.
* **Saldırı Dayanıklılığı (H3):** Gürültü, bulanıklaştırma, gama dönüşümü ve histogram eşitleme altında tüm yöntemler **%0,00 BER** verdi; en zorlayıcı saldırı olan `JPEG (q=30)` altında uyarlanabilir güç hatayı %3,12'den **%0,94**'e indirdi.
* **Gerçek Uygulama Testi (H4):** WhatsApp üzerinden standart fotoğraf olarak gönderilip indirilen 10 görüntünün tamamında mesaj **%0,00 BER** ile hatasız okundu.

---

## 🇬🇧 English Summary

### Project Overview
This project implements a spatial-domain blind image watermarking system that embeds an imperceptible 32–64 bit message into the luminance (`Y`) channel and extracts it without requiring the original image or edge map. Fixed-strength embedding (H1) is compared against **Sobel and Canny edge-guided adaptive strength control (H2)** at matched PSNR levels, and evaluated across 11 image processing attacks (H3) as well as real-world **WhatsApp** standard photo transmission (H4).

### Repository Structure
* `filigran.py` — Fixed-strength embedding, 3×3 high-pass filter + correlation-based blind extraction, and MSE/PSNR/BER metrics
* `filigran_h2.py` — Sobel and Canny edge map extraction, adaptive strength map generation, and bisection-based target PSNR scaling
* `deney_h1.py` — H1 baseline experiment script (32-bit and 64-bit payloads)
* `deney_h2.py` — H2 iso-PSNR comparison script between fixed and edge-adaptive strength
* `deney_h3.py` — H3 robustness benchmark (JPEG compression, Gaussian noise, Gaussian blur, gamma correction, histogram equalization) and plotting
* `deney_h4.py` — H4 real-world messaging app (WhatsApp) transmission and extraction test script
* `resimlerim/` — 10 test images spanning diverse scene characteristics
* `ciktilar/` — Experimental CSV results, edge/strength visualization maps, and BER comparison charts

### Key Findings
* **Adaptive Strength Gain (H2):** Across matched 40–48 dB PSNR levels, average BER decreased from **1.59%** (fixed strength) to **0.81%** (Sobel) and **0.79%** (Canny).
* **Attack Robustness (H3):** All methods achieved **0.00% BER** under Gaussian noise, blurring, gamma correction, and histogram equalization; under heavy `JPEG (q=30)` compression, edge-adaptive control reduced average BER from 3.12% to **0.94%**.
* **Messaging App Test (H4):** All 10 watermarked images sent and downloaded as standard photos via WhatsApp were decoded with **0.00% BER**.
