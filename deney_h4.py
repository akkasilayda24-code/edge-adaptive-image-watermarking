"""
deney_h4.py — H4 Gerçek Mesajlaşma Uygulaması Dayanıklılık Testi
Kullanım:
  Adım 1 (Gömme):  py deney_h4.py --mod gom
    -> 'ciktilar/h4_mesajlasma/1_gonderilecek' klasörüne 01_...png .. 10_...png üretir.
    -> Bu 10 görseli WhatsApp veya Telegram'dan (dosya/belge olarak DEĞİL, normal fotoğraf olarak)
       kendine veya bir arkadaşına gönderip geri indir.
    -> İndirdiğin 10 görseli 'ciktilar/h4_mesajlasma/2_indirilen' klasörüne koy.
       (Dosya adları 01_..., 02_... diye başlarsa otomatik eşleşir; WhatsApp isimlerini
        değiştirdiyse başına gönderim sırasına göre 01_, 02_... yazman yeterli.)

  Adım 2 (Okuma):  py deney_h4.py --mod oku
    -> İndirilen görüntüleri boyut/sıkıştırma farklarını otomatik hizalayarak okur,
       'h4_sonuclar.csv' tablosunu ve özet metrikleri üretir.
"""
import argparse, csv, pathlib
import cv2
import numpy as np
from filigran import metni_bite, biti_metne, oku, mse, psnr, ber
from filigran_h2 import guc_sekli, desen_toplami, uygula, hedef_psnr_icin_olcekle

p = argparse.ArgumentParser()
p.add_argument("--mod", choices=["gom", "oku"], required=True)
p.add_argument("--klasor", default="resimlerim")
p.add_argument("--mesaj", default="IA24")
p.add_argument("--anahtar", type=int, default=2026)
p.add_argument("--hedef-psnr", type=float, default=42.0)
p.add_argument("--max-kenar", type=int, default=1024)
p.add_argument("--yontem", default="sobel", choices=["sabit", "sobel", "canny"])
a = p.parse_args()

ANA_CIKTI = pathlib.Path("ciktilar") / "h4_mesajlasma"
GONDER_KLASOR = ANA_CIKTI / "1_gonderilecek"
INDIR_KLASOR = ANA_CIKTI / "2_indirilen"
GONDER_KLASOR.mkdir(parents=True, exist_ok=True)
INDIR_KLASOR.mkdir(parents=True, exist_ok=True)


def goruntu_oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def goruntu_yaz(yol, img):
    ok, tampon = cv2.imencode(pathlib.Path(yol).suffix, img)
    if ok:
        tampon.tofile(str(yol))


bitler = metni_bite(a.mesaj)
orijinaller = [y for y in sorted(pathlib.Path(a.klasor).iterdir())
               if y.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]

if a.mod == "gom":
    print(f"H4 Adım 1: {len(orijinaller)} görüntü '{a.yontem}' yöntemiyle ({a.hedef_psnr} dB) hazırlanıyor...\n")
    for idx, yol in enumerate(orijinaller, start=1):
        img = goruntu_oku(yol)
        h, w = img.shape[:2]
        if max(h, w) > a.max_kenar:
            k = a.max_kenar / max(h, w)
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

        sekil = np.ones(img.shape[:2], np.float32) if a.yontem == "sabit" else guc_sekli(img, a.yontem)
        W = desen_toplami(img.shape[:2], bitler, a.anahtar)
        S = hedef_psnr_icin_olcekle(img, W, sekil, a.hedef_psnr)
        fil = uygula(img, W, S)

        hedef_ad = f"{idx:02d}_{yol.stem}.png"
        goruntu_yaz(GONDER_KLASOR / hedef_ad, fil)
        print(f"  [{idx:02d}/10] Kaydedildi -> {hedef_ad} (PSNR: {psnr(img, fil):.2f} dB, boyut: {fil.shape[1]}x{fil.shape[0]})")

    print(f"\nŞimdi '{GONDER_KLASOR}' içindeki 10 görseli WhatsApp/Telegram'dan normal fotoğraf olarak gönderip")
    print(f"geri indirin ve '{INDIR_KLASOR}' klasörüne koyup 'py deney_h4.py --mod oku' komutunu çalıştırın.")

elif a.mod == "oku":
    gonderilenler = sorted([y for y in GONDER_KLASOR.iterdir() if y.suffix.lower() in (".png", ".jpg", ".jpeg")])
    indirilenler = sorted([y for y in INDIR_KLASOR.iterdir() if y.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")])

    if len(indirilenler) == 0:
        raise SystemExit(f"HATA: '{INDIR_KLASOR}' klasörü boş! İndirdiğiniz görselleri buraya koyun.")

    print(f"H4 Adım 2: {len(indirilenler)} indirilen görüntü analiz ediliyor...\n")
    print(f"{'Görüntü':<24}{'Gön. Boyut':<13}{'İnd. Boyut':<13}{'Uyg. PSNR':>10}{'BER (%)':>9}  Okunan")
    print("-" * 78)

    satirlar = []
    for gon_yol in gonderilenler:
        prefix = gon_yol.name[:3]  # "01_", "02_" ...
        eslesen = [y for y in indirilenler if y.name.startswith(prefix)]
        if not eslesen:
            print(f"UYARI: {gon_yol.name} için '{prefix}...' ile başlayan indirilen dosya bulunamadı, atlandı.")
            continue

        ind_yol = eslesen[0]
        gon_img = goruntu_oku(gon_yol)
        ind_img = goruntu_oku(ind_yol)

        gh, gw = gon_img.shape[:2]
        ih, iw = ind_img.shape[:2]

        # Mesajlaşma uygulaması çözünürlüğü küçülttüyse, korelasyon desenini hizalamak için
        # indirilen görüntüyü gönderilen boyuta geri ölçekle
        if (ih, iw) != (gh, gw):
            ind_hizali = cv2.resize(ind_img, (gw, gh), interpolation=cv2.INTER_CUBIC)
        else:
            ind_hizali = ind_img

        okunan, _ = oku(ind_hizali, len(bitler), a.anahtar)
        b_yuzde = round(ber(bitler, okunan) * 100, 2)
        uyg_psnr = round(psnr(gon_img, ind_hizali), 2)
        okunan_str = biti_metne(okunan)

        satirlar.append({
            "goruntu": gon_yol.stem,
            "gonderilen_boyut": f"{gw}x{gh}",
            "indirilen_boyut": f"{iw}x{ih}",
            "uygulama_sonrasi_psnr": uyg_psnr,
            "ber_yuzde": b_yuzde,
            "okunan_mesaj": okunan_str,
        })
        print(f"{gon_yol.stem:<24}{f'{gw}x{gh}':<13}{f'{iw}x{ih}':<13}{uyg_psnr:10.2f}{b_yuzde:9.2f}  {okunan_str}")

    if satirlar:
        with open(ANA_CIKTI / "h4_sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=satirlar[0].keys())
            w.writeheader()
            w.writerows(satirlar)
        ort_ber = np.mean([r["ber_yuzde"] for r in satirlar])
        ort_psnr = np.mean([r["uygulama_sonrasi_psnr"] for r in satirlar])
        print("-" * 78)
        print(f"ORTALAMA ({len(satirlar)} görüntü) -> Uygulama Sonrası PSNR: {ort_psnr:.2f} dB | Ortalama BER: %{ort_ber:.2f}")
        print(f"Sonuçlar kaydedildi: {ANA_CIKTI / 'h4_sonuclar.csv'}")