"""
filigran.py — H1: Sabit güçlü uzamsal filigran gömme ve KÖR okuma
==================================================================
Fikir (kısaca):
  * Mesajın her biti için gizli anahtardan (seed) üretilen rastgele bir +1/-1 deseni vardır.
  * Bit 1 ise deseni EKLERİZ, bit 0 ise ÇIKARIRIZ (parlaklık kanalına, küçük bir güçle: alfa).
  * Okurken: görüntüyü yüksek geçiren filtreden geçirir, her desenle korelasyonuna bakarız.
    Korelasyon pozitifse bit 1, negatifse bit 0.
  * Okuma orijinal görüntüye İHTİYAÇ DUYMAZ (kör okuma); yalnızca anahtar gerekir.
"""
import cv2
import numpy as np


# ----------------------------------------------------------------------------
# 1) Mesaj <-> bit dönüşümü (4 karakter = 32 bit, 8 karakter = 64 bit)
# ----------------------------------------------------------------------------
def metni_bite(metin: str) -> np.ndarray:
    """'IA24' -> 32 elemanlı 0/1 dizisi (her karakter 8 bit, ASCII)."""
    veri = np.frombuffer(metin.encode("ascii"), dtype=np.uint8)
    return np.unpackbits(veri).astype(np.int8)


def biti_metne(bitler: np.ndarray) -> str:
    """0/1 dizisi -> metin (okunamayan karakterler '?' olur)."""
    baytlar = np.packbits(bitler.astype(np.uint8))
    return "".join(chr(b) if 32 <= b < 127 else "?" for b in baytlar)


# ----------------------------------------------------------------------------
# 2) Anahtardan rastgele desenler
# ----------------------------------------------------------------------------
def desenler(anahtar: int, n_bit: int, boyut):
    """Her bit için bir +1/-1 deseni üretir (aynı anahtar -> hep aynı desenler).
    Bellek tasarrufu için tek tek üretilir (generator)."""
    rng = np.random.default_rng(anahtar)
    for _ in range(n_bit):
        yield rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=boyut)


# ----------------------------------------------------------------------------
# 3) Gömme
# ----------------------------------------------------------------------------
def gom(bgr: np.ndarray, bitler: np.ndarray, anahtar: int, alfa: float) -> np.ndarray:
    """Mesajı görüntünün parlaklık (Y) kanalına gömer. alfa = gömme gücü."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y = ycrcb[:, :, 0]

    isaretler = 2 * bitler.astype(np.float32) - 1          # 0 -> -1, 1 -> +1
    W = np.zeros_like(Y)
    for s, P in zip(isaretler, desenler(anahtar, len(bitler), Y.shape)):
        W += s * P
    W /= np.sqrt(len(bitler))   # toplam filigranın standart sapması ~1 olsun
                                # (böylece alfa, piksel başına ortalama değişim miktarıdır)

    ycrcb[:, :, 0] = np.clip(Y + alfa * W, 0, 255)
    ycrcb = np.round(ycrcb).astype(np.uint8)                # tam sayı piksellere dön
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# ----------------------------------------------------------------------------
# 4) Kör okuma
# ----------------------------------------------------------------------------
YUKSEK_GECIREN = np.array([[-1, -1, -1],
                           [-1,  8, -1],
                           [-1, -1, -1]], dtype=np.float32) / 8.0


def oku(bgr: np.ndarray, n_bit: int, anahtar: int):
    """Görüntüden n_bit bit okur. Orijinal görüntü GEREKMEZ.
    Dönüş: (bitler, korelasyon değerleri)"""
    Y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    HP = cv2.filter2D(Y, -1, YUKSEK_GECIREN)   # yüksek geçiren filtre: görüntü içeriğini zayıflatır

    korelasyon = np.array([np.mean(HP * P) for P in desenler(anahtar, n_bit, Y.shape)])
    return (korelasyon > 0).astype(np.int8), korelasyon


# ----------------------------------------------------------------------------
# 5) Ölçütler
# ----------------------------------------------------------------------------
def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = mse(a, b)
    return float("inf") if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def ber(gonderilen: np.ndarray, okunan: np.ndarray) -> float:
    return float(np.mean(gonderilen != okunan))
