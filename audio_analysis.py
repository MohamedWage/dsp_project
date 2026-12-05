import numpy as np
from scipy.io import wavfile
from utils_data import ensure_sample_data


def load_audio_mono(wav_path):
    fs, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    audio = data.astype(np.float64)
    if np.issubdtype(data.dtype, np.integer):
        audio /= float(np.iinfo(data.dtype).max)
    else:
        peak = np.max(np.abs(audio))
        if peak > 1.0:
            audio /= peak
    return fs, audio


def compute_audio_spectrum(signal, fs):
    N = len(signal)
    return np.fft.rfftfreq(N, d=1.0 / fs), np.abs(np.fft.rfft(signal)) / N


def run_audio_analysis(wav_path=None, f_hum=60.0, hum_amp=0.25):
    if wav_path is None:
        wav_path, _ = ensure_sample_data()
    fs, clean = load_audio_mono(wav_path)
    t = np.arange(len(clean)) / float(fs)
    noisy = clean + hum_amp * np.sin(2.0 * np.pi * f_hum * t)

    freqs, mag_clean = compute_audio_spectrum(clean, fs)
    _, mag_noisy = compute_audio_spectrum(noisy, fs)

    mask = (freqs >= 30.0) & (freqs <= 100.0)
    detected_freq = float(freqs[mask][int(np.argmax(mag_noisy[mask]))])

    return {
        "fs": fs,
        "nyquist_freq": fs / 2.0,
        "t": t,
        "clean_audio": clean,
        "noisy_audio": noisy,
        "freqs": freqs,
        "mag_clean": mag_clean,
        "mag_noisy": mag_noisy,
        "detected_freq": detected_freq,
    }