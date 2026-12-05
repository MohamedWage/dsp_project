import os
import cv2
import numpy as np
from scipy.io import wavfile


def ensure_sample_data(data_dir="sample_data"):
    """Generates default test WAV and Grayscale Image if none are provided."""
    os.makedirs(data_dir, exist_ok=True)
    wav_path = os.path.join(data_dir, "sample_speech.wav")
    img_path = os.path.join(data_dir, "sample_image.png")

    if not os.path.exists(wav_path):
        fs = 16000
        t = np.linspace(0, 3.0, int(fs * 3.0), endpoint=False)
        envelope = 0.5 * (1 + np.sin(2 * np.pi * 2.5 * t)) * (np.sin(2 * np.pi * 0.8 * t) > -0.2)
        speech_sim = envelope * (
            0.5 * np.sin(2 * np.pi * 220 * t)
            + 0.3 * np.sin(2 * np.pi * 440 * t)
            + 0.2 * np.sin(2 * np.pi * 880 * t)
        )
        speech_sim = speech_sim / (np.max(np.abs(speech_sim)) + 1e-8) * 0.8
        wavfile.write(wav_path, fs, (speech_sim * 32767).astype(np.int16))

    if not os.path.exists(img_path):
        H, W = 256, 256
        y, x = np.ogrid[:H, :W]
        img = ((x + y) / (H + W) * 140).astype(np.float32)
        cv2.rectangle(img, (30, 30), (110, 110), 220, -1)
        cv2.circle(img, (180, 90), 42, 40, -1)
        cv2.circle(img, (180, 90), 20, 240, -1)
        for r in range(140, 230, 15):
            for c in range(40, 220, 15):
                if ((r // 15) + (c // 15)) % 2 == 0:
                    img[r:r+15, c:c+15] = 210
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.imwrite(img_path, img)

    return wav_path, img_path