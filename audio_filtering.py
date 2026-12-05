import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter
from audio_analysis import compute_audio_spectrum, run_audio_analysis


def design_second_order_notch(f0, fs, r=0.985):
    w0 = 2.0 * np.pi * f0 / float(fs)
    cos_w0 = np.cos(w0)
    b0 = (1.0 - 2.0 * r * cos_w0 + r ** 2) / (2.0 - 2.0 * cos_w0 + 1e-12)
    b = np.array([b0, -2.0 * b0 * cos_w0, b0], dtype=np.float64)
    a = np.array([1.0, -2.0 * r * cos_w0, r ** 2], dtype=np.float64)
    poles = np.roots(a)
    return b, a, np.roots(b), poles, bool(np.all(np.abs(poles) < 1.0))


def run_audio_filtering(wav_path=None, f_hum=60.0, hum_amp=0.25, r=0.985, output_wav="filtered_output.wav"):
    s3 = run_audio_analysis(wav_path=wav_path, f_hum=f_hum, hum_amp=hum_amp)
    fs, noisy = s3["fs"], s3["noisy_audio"]
    b, a, zeros, poles, is_stable = design_second_order_notch(f0=f_hum, fs=fs, r=r)

    filtered = lfilter(b, a, noisy)
    peak = np.max(np.abs(filtered))
    filtered_norm = filtered / peak if peak > 1.0 else filtered
    wavfile.write(output_wav, int(fs), (filtered_norm * 32767).astype(np.int16))

    freqs, mag_filtered = compute_audio_spectrum(filtered, fs)
    idx = int(np.argmin(np.abs(freqs - f_hum)))
    attenuation_db = 20.0 * np.log10((float(s3["mag_noisy"][idx]) + 1e-12) / (float(mag_filtered[idx]) + 1e-12))

    return {
        "fs": fs,
        "t": s3["t"],
        "noisy_audio": noisy,
        "filtered_audio": filtered,
        "freqs": freqs,
        "mag_noisy": s3["mag_noisy"],
        "mag_filtered": mag_filtered,
        "zeros": zeros,
        "poles": poles,
        "is_stable": is_stable,
        "attenuation_db": attenuation_db,
        "saved_path": os.path.abspath(output_wav),
    }