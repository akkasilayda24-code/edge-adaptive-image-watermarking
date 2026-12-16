"""
filigran_h2.py — H2: Kenar haritasına göre UYARLANABİLİR güç
============================================================
H1'de her piksele aynı güçte (alfa) filigran ekliyorduk.
H2'de gücü piksel piksel değiştiriyoruz:
    kenarlı / dokulu bölge  -> güçlü filigran   (göz farketmez, doku filigranı saklar)
    düz bölge (gökyüzü...)  -> zayıf filigran   (göz düz yerde gürültüyü farkeder)
Okuma kısmı H1 ile AYNI (kör okuma): kenar haritası okuyucuya gerekmez.
"""
import cv2
import numpy as np
from filigran import desenler, oku, mse, psnr, ber, metni_bite, biti_metne


def parlaklik(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]


# ---------------------------------------------------------------- 1) Kenar haritası
def kenar_haritasi(bgr, yontem="sobel"):
    """Sobel: her pikselde gradyan büyüklüğü (parlaklığın ne kadar hızlı değiştiği).
       Canny: ince 0/1 kenar çizgileri."""
    Y = parlaklik(bgr)
    if yontem == "sobel":
        gx = cv2.Sobel(Y.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)   # yatay değişim
        gy = cv2.Sobel(Y.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)   # dikey değişim
        return np.sqrt(gx ** 2 + gy ** 2)
    if yontem == "canny":
        return cv2.Canny(Y, 100, 200).astype(np.float32) / 255.0
    raise ValueError(yontem)


# ---------------------------------------------------------------- 2) Güç haritası
def guc_sekli(bgr, yontem="sobel", sigma=4.0, oran_min=0.25):
    """Kenar haritasından 'güç şekli' üretir: değerler oran_min ile 1 arasında.
       1) kenar haritasını Gauss ile yumuşat  (kenarın ÇEVRESİ de güçlü olsun)
       2) %90'lık dilime göre normalle, 0-1 arasına kırp
       3) düz bölgelerde bile oran_min kadar güç bırak (hiç filigran yok olmasın)"""
    k = kenar_haritasi(bgr, yontem)
    k = cv2.GaussianBlur(k, (0, 0), sigma)
    n = np.clip(k / (np.percentile(k, 90) + 1e-6), 0, 1)
    return oran_min + (1 - oran_min) * n


# ---------------------------------------------------------------- 3) Gömme
def desen_toplami(shape, bitler, anahtar):
    """W = bütün desenlerin bit işaretiyle toplamı (H1'deki ile aynı), standart sapması ~1."""
    W = np.zeros(shape, np.float32)
    for s, P in zip(2 * bitler.astype(np.float32) - 1, desenler(anahtar, len(bitler), shape)):
        W += s * P
    return W / np.sqrt(len(bitler))


def uygula(bgr, W, S):
    """Y' = Y + S*W   (S: piksel başına güç; sabit güçte S her yerde aynı alfa)."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    ycc[:, :, 0] = np.clip(ycc[:, :, 0] + S * W, 0, 255)
    return cv2.cvtColor(np.round(ycc).astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def hedef_psnr_icin_olcekle(bgr, W, sekil, hedef_psnr, tur=12):
    """Güç şeklini bir 'k' sayısıyla çarpıp PSNR'ı tam hedefe getirir (ikiye bölme yöntemi).
       Böylece sabit ve uyarlanabilir yöntemler AYNI görünmezlik düzeyinde karşılaştırılır."""
    alt, ust = 0.05, 20.0
    for _ in range(tur):
        k = (alt + ust) / 2
        p = psnr(bgr, uygula(bgr, W, k * sekil))
        if p > hedef_psnr: alt = k      # hâlâ fazla görünmez -> gücü artırabiliriz
        else: ust = k
    k = (alt + ust) / 2
    return k * sekil
