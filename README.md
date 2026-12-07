# Edge-Guided Adaptive Strength Control in Invisible Image Watermarking

A spatial-domain, **blind** digital image watermarking system implemented in **Python** without relying on machine learning or external decoders. The method embeds a **32–64 bit** payload into the image's **luminance channel** using secret-key pseudo-random patterns and dynamically modulates embedding strength based on **Sobel / Canny** edge maps to balance visual imperceptibility and robustness.

## Methodology
- **Luminance-Channel Spatial Embedding:** Embeds watermark bits directly into the luminance channel while preserving original color channels.
- **Secret-Key Pattern Modulation:** Encodes each bit by adding a secret-key-generated pseudo-random pattern scaled by local embedding strength.
- **Blind Correlation Extraction:** Recovers the embedded bits by applying a **high-pass filter** to the target image and computing correlation against the secret-key patterns—requiring **neither the original cover image nor the edge map**.
- **Edge-Guided Adaptive Strength:** Uses Sobel/Canny edge detection to apply higher embedding strength in high-frequency textured regions and lower strength in smooth areas.

## Project Roadmap & Progress
- [x] **Phase 1 (H1):** Fixed-strength spatial watermarking and blind correlation decoding for 32-bit and 64-bit payloads (`BER = 0`, `PSNR ≥ 38 dB` on unattacked images).
- [ ] **Phase 2 (H2):** Edge-map-guided adaptive strength control to reduce post-attack BER at equivalent PSNR levels.
- [ ] **Phase 3 (H3):** Robustness benchmarking against JPEG compression, Gaussian noise, Gaussian blur, gamma correction, and histogram equalization.
- [ ] **Phase 4 (H4):** Real-world messaging platform compression & transmission robustness tests.

## Repository Structure
```text
edge-adaptive-image-watermarking/
├── resimlerim/           # Cover test images
├── ciktilar_32bit/       # Watermarked outputs (32-bit payload experiments)
├── ciktilar_64bit/       # Watermarked outputs (64-bit payload experiments)
├── filigran.py           # Core embedding and blind correlation extraction module
├── deney_h1.py           # Phase 1 (32-bit & 64-bit) evaluation script
└── README.md
```

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/akkasilayda24-code/edge-adaptive-image-watermarking.git](https://github.com/akkasilayda24-code/edge-adaptive-image-watermarking.git)
   cd edge-adaptive-image-watermarking
   ```

2. **Install dependencies:**
   ```bash
   pip install opencv-python numpy
   ```

3. **Run watermarking and Phase 1 experiments:**
   ```bash
   python deney_h1.py --klasor resimlerim --mesaj IA24
   python deney_h1.py --klasor resimlerim --mesaj SGIPROJE
   
   ```

## Evaluation Metrics
- **Imperceptibility:** Mean Squared Error (**MSE**) and Peak Signal-to-Noise Ratio (**PSNR**, dB)
- **Robustness:** Bit Error Rate (**BER**) across payload capacities and image processing attacks
