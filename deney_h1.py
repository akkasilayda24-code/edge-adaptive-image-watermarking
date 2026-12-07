"""
deney_h1.py — H1 deneyi: farklı alfa değerlerinde PSNR ve BER ölçümü
Kullanım:
    python deney_h1.py                          # resimlerim klasöründeki görüntülerle
    python deney_h1.py --klasor resimlerim      # kendi görüntülerinle
    python deney_h1.py --mesaj SGIPROJE         # 8 karakter = 64 bit
"""
import argparse, csv, pathlib
import cv2
import numpy as np
from filigran import metni_bite, biti_metne, gom, oku, mse, psnr, ber

p = argparse.ArgumentParser()
p.add_argument("--klasor", default="resimlerim", help="görüntü klasörü (boşsa skimage örnekleri)")
p.add_argument("--mesaj", default="IA24", help="4 karakter=32 bit, 8 karakter=64 bit")
p.add_argument("--anahtar", type=int, default=12345)
p.add_argument("--alfalar", nargs="*", type=float, default=[1, 2, 2.5, 3])
p.add_argument("--max-kenar", type=int, default=1024, help="büyük görüntüleri küçült (hız için)")
a = p.parse_args()

# Çıktı klasörü bit sayısına göre ayrılır: 32 bit -> ciktilar_32bit, 64 bit -> ciktilar_64bit
# (böylece bir deney diğerinin üzerine yazmaz)
CIKTI = pathlib.Path(f"ciktilar_{len(a.mesaj) * 8}bit"); CIKTI.mkdir(exist_ok=True)


def goruntu_oku(yol):
    """Windows'ta cv2.imread Türkçe karakterli (ı, ş, ü...) dosya yollarını okuyamaz.
    Bu yüzden dosyayı önce baytlar olarak okuyup cv2.imdecode ile görüntüye çeviriyoruz."""
    veri = np.fromfile(str(yol), dtype=np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


def goruntu_yaz(yol, img):
    """cv2.imwrite'ın Türkçe karakterli yol sorununa karşı güvenli karşılığı."""
    ok, tampon = cv2.imencode(pathlib.Path(yol).suffix, img)
    if ok:
        tampon.tofile(str(yol))



def goruntuleri_yukle():
    if a.klasor:
        for yol in sorted(pathlib.Path(a.klasor).iterdir()):
            if yol.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                img = goruntu_oku(yol)
                if img is None:
                    print(f"UYARI: okunamadı, atlandı -> {yol.name}")
                    continue
                yield yol.stem, img
    else:
        import skimage.data as d
        for ad in ["astronaut", "coffee", "chelsea", "rocket", "camera", "moon",
                   "immunohistochemistry", "brick", "grass", "coins"]:
            x = getattr(d, ad)()
            x = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) if x.ndim == 2 else cv2.cvtColor(x, cv2.COLOR_RGB2BGR)
            yield ad, x


bitler = metni_bite(a.mesaj)
print(f"Mesaj: '{a.mesaj}'  ->  {len(bitler)} bit  |  anahtar={a.anahtar}\n")
print(f"{'görüntü':<22}{'alfa':>5}{'MSE':>8}{'PSNR':>8}{'BER':>7}  okunan mesaj")
print("-" * 62)

satirlar = []
for ad, img in goruntuleri_yukle():
    h, w = img.shape[:2]
    if max(h, w) > a.max_kenar:
        k = a.max_kenar / max(h, w)
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    for alfa in a.alfalar:
        fil = gom(img, bitler, a.anahtar, alfa)
        okunan, kor = oku(fil, len(bitler), a.anahtar)
        s = dict(goruntu=ad, alfa=alfa, mse=mse(img, fil), psnr=psnr(img, fil), ber=ber(bitler, okunan))
        satirlar.append(s)
        print(f"{ad:<22}{alfa:5.1f}{s['mse']:8.2f}{s['psnr']:8.2f}{s['ber']:7.3f}  {biti_metne(okunan)}")
        if alfa == 3:   # görsel çıktı: orijinal | filigranlı | fark (x20 büyütülmüş)
            fark = np.clip(np.abs(fil.astype(int) - img.astype(int)) * 20, 0, 255).astype(np.uint8)
            goruntu_yaz(CIKTI / f"{ad}_uclu.png", np.hstack([img, fil, fark]))

with open(CIKTI / "h1_sonuclar.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=satirlar[0].keys()); w.writeheader(); w.writerows(satirlar)

print("\n=== ÖZET (alfa başına ortalama) ===")
print(f"{'alfa':>5}{'ort. PSNR':>11}{'min PSNR':>10}{'ort. BER':>10}{'PSNR>=38 olan':>15}")
for alfa in a.alfalar:
    s = [x for x in satirlar if x["alfa"] == alfa]
    ps = [x["psnr"] for x in s]
    print(f"{alfa:5.1f}{np.mean(ps):11.2f}{np.min(ps):10.2f}{np.mean([x['ber'] for x in s]):10.3f}"
          f"{sum(p >= 38 for p in ps):>10}/{len(s)}")
print(f"\nSonuçlar: {CIKTI/'h1_sonuclar.csv'}  |  görseller: {CIKTI}/*_uclu.png")