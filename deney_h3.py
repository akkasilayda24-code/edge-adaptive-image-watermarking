"""
deney_h3.py — H3 Dayanıklılık Deneyleri
Test edilen saldırılar:
  1. Saldırısız (referans)
  2. JPEG sıkıştırma (q=70, q=50, q=30)
  3. Gauss gürültüsü (sigma=3, sigma=6)
  4. Gauss bulanıklaştırma (3x3, 5x5)
  5. Gama dönüşümü (gamma=0.7, gamma=1.5)
  6. Histogram eşitleme (Y kanalında)

Çıktılar (ciktilar/h3_dayaniklilik klasörüne kaydedilir):
  - h3_detayli_sonuclar.csv  : Görüntü bazlı tüm MSE, PSNR, BER kayıtları
  - h3_ozet_tablo.csv        : Saldırı ve yöntem bazlı ortalama tablo
  - h3_ber_grafik.png        : Sunum ve rapor için BER-saldırı karşılaştırma grafiği
  - ornek_saldirilar.png     : Bir örnek görüntü üzerinde saldırıların görsel etkisi
"""
import argparse, csv, pathlib
import cv2
import numpy as np
import matplotlib.pyplot as plt
from filigran import metni_bite, biti_metne, oku, mse, psnr, ber
from filigran_h2 import guc_sekli, desen_toplami, uygula, hedef_psnr_icin_olcekle

p = argparse.ArgumentParser()
p.add_argument("--klasor", default="resimlerim")
p.add_argument("--mesaj", default="IA24", help="4 karakter = 32 bit")
p.add_argument("--anahtar", type=int, default=2026)
p.add_argument("--hedef-psnr", type=float, default=42.0, help="Tüm yöntemlerin eşitleneceği PSNR (dB)")
p.add_argument("--max-kenar", type=int, default=1024)
a = p.parse_args()

CIKTI = pathlib.Path("ciktilar") / "h3_dayaniklilik"
CIKTI.mkdir(parents=True, exist_ok=True)


def goruntu_oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def goruntu_yaz(yol, img):
    ok, tampon = cv2.imencode(pathlib.Path(yol).suffix, img)
    if ok:
        tampon.tofile(str(yol))


# ---- H3 Saldırı Fonksiyonları ----
def saldiri_jpeg(img, q):
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def saldiri_gurultu(img, sigma, tohum=42):
    rng = np.random.default_rng(tohum)
    return np.clip(np.round(img.astype(np.float32) + rng.normal(0, sigma, img.shape)), 0, 255).astype(np.uint8)


def saldiri_bulanik(img, k):
    return cv2.GaussianBlur(img, (k, k), 0)


def saldiri_gama(img, gamma):
    norm = img.astype(np.float32) / 255.0
    return np.clip(np.round(255.0 * (norm ** gamma)), 0, 255).astype(np.uint8)


def saldiri_hist_esitleme(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


SALDIRILAR = {
    "Yok (Referans)": lambda x: x,
    "JPEG (q=70)": lambda x: saldiri_jpeg(x, 70),
    "JPEG (q=50)": lambda x: saldiri_jpeg(x, 50),
    "JPEG (q=30)": lambda x: saldiri_jpeg(x, 30),
    "Gauss Gürültü (s=3)": lambda x: saldiri_gurultu(x, 3),
    "Gauss Gürültü (s=6)": lambda x: saldiri_gurultu(x, 6),
    "Bulanıklaştırma (3x3)": lambda x: saldiri_bulanik(x, 3),
    "Bulanıklaştırma (5x5)": lambda x: saldiri_bulanik(x, 5),
    "Gama (g=0.7)": lambda x: saldiri_gama(x, 0.7),
    "Gama (g=1.5)": lambda x: saldiri_gama(x, 1.5),
    "Histogram Eşitleme": saldiri_hist_esitleme,
}

YONTEMLER = ["sabit", "sobel", "canny"]
bitler = metni_bite(a.mesaj)
dosyalar = [y for y in sorted(pathlib.Path(a.klasor).iterdir())
            if y.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]

detay_satirlar = []
ozet_havuz = {}  # (yontem, saldiri) -> list of (mse, psnr, ber)

print(f"H3 Deneyi Başlıyor | Mesaj: '{a.mesaj}' ({len(bitler)} bit) | Hedef PSNR: {a.hedef_psnr} dB\n")

for idx, yol in enumerate(dosyalar):
    img = goruntu_oku(yol)
    if img is None:
        continue
    h, w = img.shape[:2]
    if max(h, w) > a.max_kenar:
        k = a.max_kenar / max(h, w)
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

    sekiller = {
        "sabit": np.ones(img.shape[:2], np.float32),
        "sobel": guc_sekli(img, "sobel"),
        "canny": guc_sekli(img, "canny"),
    }
    W = desen_toplami(img.shape[:2], bitler, a.anahtar)

    for yon in YONTEMLER:
        S = hedef_psnr_icin_olcekle(img, W, sekiller[yon], a.hedef_psnr)
        fil = uygula(img, W, S)
        gomme_mse = mse(img, fil)
        gomme_psnr = psnr(img, fil)

        # İlk görüntüde Sobel için saldırı sonrası görsel şerit kaydet
        if idx == 0 and yon == "sobel":
            ornekler = [
                saldiri_jpeg(fil, 30),
                saldiri_gurultu(fil, 6),
                saldiri_bulanik(fil, 3),
                saldiri_gama(fil, 1.5),
                saldiri_hist_esitleme(fil),
            ]
            # Görselleri yan yana birleştir (yükseklik 300px olacak şekilde ölçekle)
            kucukler = []
            for o in ornekler:
                oran = 300 / o.shape[0]
                kucukler.append(cv2.resize(o, (int(o.shape[1] * oran), 300)))
            goruntu_yaz(CIKTI / f"ornek_saldirilar_{yol.stem}.png", np.hstack(kucukler))

        for sad_adi, sad_fn in SALDIRILAR.items():
            saldirili = sad_fn(fil)
            okunan, _ = oku(saldirili, len(bitler), a.anahtar)
            b_orani = ber(bitler, okunan)
            saldiri_psnr = psnr(img, saldirili)

            detay_satirlar.append({
                "goruntu": yol.stem,
                "yontem": yon,
                "saldiri": sad_adi,
                "gomme_mse": round(gomme_mse, 3),
                "gomme_psnr": round(gomme_psnr, 2),
                "saldiri_sonrasi_psnr": round(saldiri_psnr, 2),
                "ber_yuzde": round(b_orani * 100, 2),
                "okunan_mesaj": biti_metne(okunan),
            })
            ozet_havuz.setdefault((yon, sad_adi), []).append((gomme_mse, gomme_psnr, saldiri_psnr, b_orani * 100))

    print(f"Tamamlandı ({idx+1}/{len(dosyalar)}): {yol.name}")

# 1) Detaylı CSV
with open(CIKTI / "h3_detayli_sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=detay_satirlar[0].keys())
    w.writeheader()
    w.writerows(detay_satirlar)

# 2) Özet CSV ve Terminal Çıktısı
ozet_satirlar = []
print("\n=== H3 ÖZET TABLO (10 Görüntü Ortalaması) ===")
print(f"{'Saldırı':<24}{'Sabit BER%':>12}{'Sobel BER%':>12}{'Canny BER%':>12}{'Saldırı PSNR':>14}")
print("-" * 74)

for sad_adi in SALDIRILAR:
    row = {"saldiri": sad_adi}
    for yon in YONTEMLER:
        vals = ozet_havuz[(yon, sad_adi)]
        row[f"{yon}_ber"] = round(float(np.mean([v[3] for v in vals])), 2)
        row[f"{yon}_saldiri_psnr"] = round(float(np.mean([v[2] for v in vals])), 2)
    ozet_satirlar.append(row)
    print(f"{sad_adi:<24}{row['sabit_ber']:12.2f}{row['sobel_ber']:12.2f}"
          f"{row['canny_ber']:12.2f}{row['sobel_saldiri_psnr']:11.2f} dB")

with open(CIKTI / "h3_ozet_tablo.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=ozet_satirlar[0].keys())
    w.writeheader()
    w.writerows(ozet_satirlar)

# 3) BER - Saldırı Grafiği (Sunum ve Rapor için)
saldiri_isimleri = list(SALDIRILAR.keys())
x = np.arange(len(saldiri_isimleri))
genislik = 0.26

fig, ax = plt.subplots(figsize=(13, 5.5))
ax.bar(x - genislik, [r["sabit_ber"] for r in ozet_satirlar], genislik, label="Sabit Güç (H1)", color="#7f8c8d")
ax.bar(x,            [r["sobel_ber"] for r in ozet_satirlar], genislik, label="Sobel Uyarlanabilir (H2)", color="#2980b9")
ax.bar(x + genislik, [r["canny_ber"] for r in ozet_satirlar], genislik, label="Canny Uyarlanabilir (H2)", color="#27ae60")

ax.set_ylabel("Ortalama Bit Hata Oranı - BER (%)")
ax.set_title(f"Saldırılara Karşı Dayanıklılık Karşılaştırması (Hedef Gömme PSNR = {a.hedef_psnr} dB, n={len(dosyalar)} görüntü)")
ax.set_xticks(x)
ax.set_xticklabels(saldiri_isimleri, rotation=28, ha="right")
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(CIKTI / "h3_ber_grafik.png", dpi=200)
print(f"\nTüm H3 çıktıları '{CIKTI}' klasörüne kaydedildi!")