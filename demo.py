"""
demo.py — Hoca Yanında Tek Komutluk Canlı Gösterim Betiği
Kullanım:
  py demo.py --mesaj YZM2
  py demo.py --mesaj SGI1 --jpeg 30
  py demo.py --mesaj 2026 --resim resimlerim/portre.jpg
"""
import argparse, pathlib, random
import cv2
import numpy as np
from filigran import metni_bite, biti_metne, oku, psnr, ber
from filigran_h2 import guc_sekli, desen_toplami, uygula, hedef_psnr_icin_olcekle

p = argparse.ArgumentParser()
p.add_argument("--mesaj", default="YZM2", help="4 veya 8 karakterlik ASCII mesaj (Türkçe karakter kullanmayın)")
p.add_argument("--resim", default=None, help="Belirli bir görüntü yolu (boş bırakılırsa resimlerim/ içinden rastgele seçer)")
p.add_argument("--jpeg", type=int, default=50, help="Uygulanacak JPEG sıkıştırma kalitesi (1-100)")
p.add_argument("--psnr", type=float, default=42.0, help="Hedef görünmezlik düzeyi (dB)")
p.add_argument("--anahtar", type=int, default=2026)
a = p.parse_args()

# 1. Görüntü yolunu belirle (belirtilmediyse resimlerim/ klasöründen rastgele seç)
if a.resim is None:
    adaylar = [
        f for f in pathlib.Path("resimlerim").iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not adaylar:
        raise SystemExit("HATA: 'resimlerim/' klasöründe uygun görüntü bulunamadı!")
    secilen_yol = random.choice(adaylar)
else:
    secilen_yol = pathlib.Path(a.resim)

veri = np.fromfile(str(secilen_yol), dtype=np.uint8)
img = cv2.imdecode(veri, cv2.IMREAD_COLOR)
if img is None:
    raise SystemExit(f"HATA: '{secilen_yol}' okunamadı!")

h, w = img.shape[:2]
if max(h, w) > 800:
    k = 800 / max(h, w)
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

# 2. Sobel kenar haritasına göre uyarlanabilir filigran gömme
bitler = metni_bite(a.mesaj)
sekil = guc_sekli(img, "sobel")
W = desen_toplami(img.shape[:2], bitler, a.anahtar)
S = hedef_psnr_icin_olcekle(img, W, sekil, a.psnr)
fil = uygula(img, W, S)

# 3. JPEG sıkıştırma saldırısı uygula ve kör okuma yap
_, enc = cv2.imencode(".jpg", fil, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg])
saldirili = cv2.imdecode(enc, cv2.IMREAD_COLOR)
okunan, _ = oku(saldirili, len(bitler), a.anahtar)

# 4. Sonuçları terminale yazdır
print("\n" + "=" * 52)
print(f"  Seçilen Görüntü  : {secilen_yol.name}")
print(f"  Gömülen Mesaj    : '{a.mesaj}' ({len(bitler)} bit)")
print(f"  Gömme Kalitesi   : {psnr(img, fil):.2f} dB (PSNR)")
print(f"  Uygulanan Saldırı: JPEG (kalite = {a.jpeg})")
print(f"  Okunan Mesaj     : '{biti_metne(okunan)}'")
print(f"  Bit Hata Oranı   : %{ber(bitler, okunan) * 100:.2f}")
print("=" * 52 + "\n")

# 5. Yan yana görsel pencere aç (Orijinal | Sobel Haritası | JPEG Sonrası | 20x Fark)
sobel_gorsel = cv2.cvtColor(
    (255 * (sekil - sekil.min()) / (sekil.max() - sekil.min() + 1e-9)).astype(np.uint8),
    cv2.COLOR_GRAY2BGR,
)
fark = np.clip(np.abs(fil.astype(int) - img.astype(int)) * 20, 0, 255).astype(np.uint8)
panel = np.hstack([img, sobel_gorsel, saldirili, fark])

if panel.shape[1] > 1400:
    oran = 1400 / panel.shape[1]
    panel = cv2.resize(panel, (1400, int(panel.shape[0] * oran)))

cv2.imshow(
    f"Canli Demo [{secilen_yol.name}]: '{a.mesaj}' -> '{biti_metne(okunan)}' (Kapatmak icin bir tusa basin)",
    panel,
)
cv2.waitKey(0)
cv2.destroyAllWindows()