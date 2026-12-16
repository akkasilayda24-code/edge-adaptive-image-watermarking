"""
deney_h2.py — H2 deneyi: sabit güç ile uyarlanabilir gücü AYNI PSNR'da karşılaştır
Kullanım:  py deney_h2.py
"""
import argparse, csv, pathlib
import cv2
import numpy as np
from filigran import metni_bite, oku, psnr, ber
from filigran_h2 import (kenar_haritasi, guc_sekli, desen_toplami, uygula,
                         hedef_psnr_icin_olcekle)

p = argparse.ArgumentParser()
p.add_argument("--klasor", default="resimlerim")
p.add_argument("--hedefler", nargs="*", type=float, default=[40.0, 44.0, 46.0, 48.0], help="eşitlenecek PSNR değerleri (dB)")
p.add_argument("--tekrar", type=int, default=3, help="her görüntü için kaç farklı anahtar/mesaj")
p.add_argument("--max-kenar", type=int, default=1024)
a = p.parse_args()
CIKTI = pathlib.Path("ciktilar_h2"); CIKTI.mkdir(exist_ok=True)


def goruntu_oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)

def goruntu_yaz(yol, img):
    ok, tampon = cv2.imencode(pathlib.Path(yol).suffix, img)
    if ok: tampon.tofile(str(yol))

# ---- saldırılar (H3'te genişleyecek; şimdilik H2'yi sınamak için iki tane) ----
def jpeg(img, q):
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)

def gurultu(img, sigma, tohum=0):
    rng = np.random.default_rng(tohum)
    return np.clip(np.round(img + rng.normal(0, sigma, img.shape)), 0, 255).astype(np.uint8)

SALDIRILAR = {"yok": lambda x: x,
              "JPEG q=70": lambda x: jpeg(x, 70), "JPEG q=50": lambda x: jpeg(x, 50),
              "JPEG q=30": lambda x: jpeg(x, 30),
              "Gauss s=3": lambda x: gurultu(x, 3), "Gauss s=6": lambda x: gurultu(x, 6)}
YONTEMLER = ["sabit", "sobel", "canny"]

dosyalar = [y for y in sorted(pathlib.Path(a.klasor).iterdir()) if y.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
sonuc = {}   # (hedef, yontem, saldiri) -> BER listesi
for yol in dosyalar:
    img = goruntu_oku(yol)
    h, w = img.shape[:2]
    if max(h, w) > a.max_kenar:
        k = a.max_kenar / max(h, w); img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    sekiller = {"sabit": np.ones(img.shape[:2], np.float32),
                "sobel": guc_sekli(img, "sobel"), "canny": guc_sekli(img, "canny")}
    for t in range(a.tekrar):
        anahtar = 1000 + t
        bitler = np.random.default_rng(anahtar).integers(0, 2, 32).astype(np.int8)   # rastgele 32 bit
        W = desen_toplami(img.shape[:2], bitler, anahtar)
        for hedef in a.hedefler:
            for yon in YONTEMLER:
                S = hedef_psnr_icin_olcekle(img, W, sekiller[yon], hedef)
                fil = uygula(img, W, S)
                for sad, f in SALDIRILAR.items():
                    okunan, _ = oku(f(fil), 32, anahtar)
                    sonuc.setdefault((hedef, yon, sad), []).append(ber(bitler, okunan))
    # görsel: orijinal | sobel güç haritası | canny güç haritası | filigranlı (hedef 40) | fark x20
    if t == a.tekrar - 1:
        hedef = a.hedefler[0]
        S = hedef_psnr_icin_olcekle(img, W, sekiller["sobel"], hedef); fil = uygula(img, W, S)
        gs = lambda s: cv2.cvtColor((255 * (s - s.min()) / (s.max() - s.min() + 1e-9)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        fark = np.clip(np.abs(fil.astype(int) - img.astype(int)) * 20, 0, 255).astype(np.uint8)
        goruntu_yaz(CIKTI / f"{yol.stem}_guc_haritasi.png", np.hstack([img, gs(sekiller["sobel"]), gs(sekiller["canny"]), fark]))
    print("bitti:", yol.name, flush=True)

print("\nHer hücre: ortalama BER (%), 0 = mesaj tamamen doğru okundu  |  n =", len(dosyalar) * a.tekrar, "okuma")
for hedef in a.hedefler:
    print(f"\n=== Aynı PSNR = {hedef:.0f} dB ===")
    print(f"{'saldırı':<12}" + "".join(f"{y:>9}" for y in YONTEMLER))
    for sad in SALDIRILAR:
        print(f"{sad:<12}" + "".join(f"{100*np.mean(sonuc[(hedef,y,sad)]):9.2f}" for y in YONTEMLER))
with open(CIKTI / "h2_sonuclar.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["hedef_psnr", "yontem", "saldiri", "ort_ber", "n"])
    for (h_, y, s), v in sonuc.items(): wr.writerow([h_, y, s, np.mean(v), len(v)])
