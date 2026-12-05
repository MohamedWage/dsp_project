import os
import matplotlib.pyplot as plt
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

    zeros = np.roots(b)
    poles = np.roots(a)
    is_stable = bool(np.all(np.abs(poles) < 1.0))

    return {
        "b": b,
        "a": a,
        "w0": w0,
        "r": r,
        "zeros": zeros,
        "poles": poles,
        "is_stable": is_stable,
    }


def apply_notch_and_save(noisy_audio, fs, b, a, output_wav="filtered_output.wav"):
    filtered = lfilter(b, a, noisy_audio)
    peak = np.max(np.abs(filtered))
    filtered_norm = filtered / peak if peak > 1.0 else filtered
    wavfile.write(output_wav, int(fs), (filtered_norm * 32767).astype(np.int16))
    return filtered, os.path.abspath(output_wav)


def run_audio_filtering(wav_path=None, f_hum=60.0, hum_amp=0.25, r=0.985, output_wav="filtered_output.wav"):
    s3 = run_audio_analysis(wav_path=wav_path, f_hum=f_hum, hum_amp=hum_amp)
    fs = s3["fs"]
    noisy_audio = s3["noisy_audio"]

    filt_design = design_second_order_notch(f0=f_hum, fs=fs, r=r)
    filtered_audio, saved_path = apply_notch_and_save(
        noisy_audio, fs, filt_design["b"], filt_design["a"], output_wav=output_wav
    )

    freqs, mag_filtered = compute_audio_spectrum(filtered_audio, fs)
    idx_hum = int(np.argmin(np.abs(freqs - f_hum)))
    before_mag = float(s3["mag_noisy"][idx_hum])
    after_mag = float(mag_filtered[idx_hum])
    attenuation_db = 20.0 * np.log10((before_mag + 1e-12) / (after_mag + 1e-12))

    return {
        "fs": fs,
        "t": s3["t"],
        "clean_audio": s3["clean_audio"],
        "noisy_audio": noisy_audio,
        "filtered_audio": filtered_audio,
        "freqs": freqs,
        "mag_clean": s3["mag_clean"],
        "mag_noisy": s3["mag_noisy"],
        "mag_filtered": mag_filtered,
        "f_hum": f_hum,
        "r": r,
        "b": filt_design["b"],
        "a": filt_design["a"],
        "zeros": filt_design["zeros"],
        "poles": filt_design["poles"],
        "is_stable": filt_design["is_stable"],
        "attenuation_db": attenuation_db,
        "saved_path": saved_path,
    }


if __name__ == "__main__":
    res = run_audio_filtering()
    print(f"Stable: {res['is_stable']} | Attenuation: {res['attenuation_db']:.2f} dB | Saved: {res['saved_path']}")
    fig, axs = plt.subplots(2, 1, figsize=(10, 7))
    zoom = res["freqs"] <= 500

    axs[0].plot(res["freqs"][zoom], res["mag_noisy"][zoom], label="Noisy", color="tab:red", alpha=0.8)
    axs[0].plot(res["freqs"][zoom], res["mag_filtered"][zoom], label="Filtered", color="tab:green")
    axs[0].set_title(f"Spectrum Before vs After Notch Filter (Attenuation = {res['attenuation_db']:.2f} dB)")
    axs[0].set_xlabel("Frequency (Hz)")
    axs[0].set_ylabel("Magnitude")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    max_s = min(len(res["t"]), int(0.08 * res["fs"]))
    axs[1].plot(res["t"][:max_s], res["noisy_audio"][:max_s], label="Noisy", alpha=0.5, color="tab:red")
    axs[1].plot(res["t"][:max_s], res["filtered_audio"][:max_s], label="Filtered", color="tab:green")
    axs[1].set_title("Time-Domain Audio Before vs After Filtering")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Normalized Amplitude")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()