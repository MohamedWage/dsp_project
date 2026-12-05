import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from utils_data import ensure_sample_data


def load_audio_mono(wav_path):
    fs, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float64) / max_val
    else:
        audio = data.astype(np.float64)
        peak = np.max(np.abs(audio))
        if peak > 1.0:
            audio = audio / peak
    return fs, audio


def add_hum_interference(clean_audio, fs, f_hum=60.0, hum_amp=0.25):
    t = np.arange(len(clean_audio)) / float(fs)
    interference = hum_amp * np.sin(2.0 * np.pi * f_hum * t)
    noisy_audio = clean_audio + interference
    return t, noisy_audio, interference


def compute_audio_spectrum(signal, fs):
    N = len(signal)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(signal)) / N
    return freqs, mag


def detect_interference_freq(freqs, mag, search_min=30.0, search_max=100.0):
    mask = (freqs >= search_min) & (freqs <= search_max)
    sub_freqs = freqs[mask]
    sub_mag = mag[mask]
    peak_idx = int(np.argmax(sub_mag))
    return float(sub_freqs[peak_idx]), float(sub_mag[peak_idx])


def run_audio_analysis(wav_path=None, f_hum=60.0, hum_amp=0.25):
    if wav_path is None:
        wav_path, _ = ensure_sample_data()

    fs, clean_audio = load_audio_mono(wav_path)
    t, noisy_audio, interference = add_hum_interference(clean_audio, fs, f_hum=f_hum, hum_amp=hum_amp)

    freqs, mag_clean = compute_audio_spectrum(clean_audio, fs)
    _, mag_noisy = compute_audio_spectrum(noisy_audio, fs)
    detected_freq, peak_mag = detect_interference_freq(freqs, mag_noisy)

    return {
        "wav_path": wav_path,
        "fs": fs,
        "nyquist_freq": fs / 2.0,
        "t": t,
        "clean_audio": clean_audio,
        "noisy_audio": noisy_audio,
        "f_hum": f_hum,
        "hum_amp": hum_amp,
        "freqs": freqs,
        "mag_clean": mag_clean,
        "mag_noisy": mag_noisy,
        "detected_freq": detected_freq,
        "peak_mag": peak_mag,
    }


if __name__ == "__main__":
    res = run_audio_analysis(f_hum=60.0)
    print(f"fs={res['fs']} Hz | Nyquist={res['nyquist_freq']} Hz | Detected={res['detected_freq']:.2f} Hz")
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    max_s = min(len(res["t"]), int(0.1 * res["fs"]))

    axs[0, 0].plot(res["t"][:max_s], res["clean_audio"][:max_s])
    axs[0, 0].set_title("Clean Waveform")
    axs[0, 0].set_xlabel("Time (s)")
    axs[0, 0].set_ylabel("Normalized Amplitude")
    axs[0, 0].grid(True, alpha=0.3)

    axs[0, 1].plot(res["t"][:max_s], res["noisy_audio"][:max_s], color="tab:red")
    axs[0, 1].set_title(f"Noisy Waveform (+{res['f_hum']} Hz)")
    axs[0, 1].set_xlabel("Time (s)")
    axs[0, 1].set_ylabel("Normalized Amplitude")
    axs[0, 1].grid(True, alpha=0.3)

    zoom = res["freqs"] <= 1000
    axs[1, 0].plot(res["freqs"][zoom], res["mag_clean"][zoom])
    axs[1, 0].set_title("Clean Spectrum")
    axs[1, 0].set_xlabel("Frequency (Hz)")
    axs[1, 0].set_ylabel("Magnitude")
    axs[1, 0].grid(True, alpha=0.3)

    axs[1, 1].plot(res["freqs"][zoom], res["mag_noisy"][zoom], color="tab:red")
    axs[1, 1].axvline(res["detected_freq"], color="black", ls="--", label=f"Peak: {res['detected_freq']:.1f} Hz")
    axs[1, 1].set_title("Noisy Spectrum")
    axs[1, 1].set_xlabel("Frequency (Hz)")
    axs[1, 1].set_ylabel("Magnitude")
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()