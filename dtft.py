import matplotlib.pyplot as plt
import numpy as np


def generate_math_signal(N=64, fs=1000.0, f1=50.0, a1=1.0, f2=180.0, a2=0.7, noise_std=0.25, seed=42):
    rng = np.random.default_rng(seed)
    n = np.arange(N)
    t = n / fs
    s1 = a1 * np.sin(2 * np.pi * f1 * t)
    s2 = a2 * np.cos(2 * np.pi * f2 * t)
    noise = rng.normal(0.0, noise_std, size=N)
    x = s1 + s2 + noise
    return n, t, x, (s1, s2, noise)


def compute_dtft_manual(x, num_freqs=512):
    N = len(x)
    omega = np.linspace(-np.pi, np.pi, num_freqs)
    X = np.zeros(num_freqs, dtype=np.complex128)

    for k in range(num_freqs):
        w = omega[k]
        acc = 0.0 + 0.0j
        for n in range(N):
            acc += x[n] * np.exp(-1j * w * n)
        X[k] = acc

    magnitude = np.abs(X)
    phase = np.angle(X)
    return omega, X, magnitude, phase


def run_dtft(N=64, fs=1000.0, f1=50.0, f2=180.0, noise_std=0.25, num_freqs=512):
    n, t, x, components = generate_math_signal(
        N=N, fs=fs, f1=f1, f2=f2, noise_std=noise_std
    )
    omega, X, mag, phase = compute_dtft_manual(x, num_freqs=num_freqs)
    return {
        "n": n,
        "t": t,
        "x": x,
        "components": components,
        "omega": omega,
        "X": X,
        "magnitude": mag,
        "phase": phase,
        "params": {"N": N, "fs": fs, "f1": f1, "f2": f2, "noise_std": noise_std},
    }


if __name__ == "__main__":
    res = run_dtft()
    fig, axs = plt.subplots(3, 1, figsize=(9, 8))

    axs[0].stem(res["n"], res["x"], basefmt=" ")
    axs[0].set_title("Discrete-Time Signal x[n]")
    axs[0].set_xlabel("Sample Index (n)")
    axs[0].set_ylabel("Amplitude x[n]")
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(res["omega"], res["magnitude"])
    axs[1].set_title("DTFT Magnitude Spectrum |X(e^jw)|")
    axs[1].set_xlabel("Angular Frequency w (rad/sample)")
    axs[1].set_ylabel("Magnitude |X(e^jw)|")
    axs[1].grid(True, alpha=0.3)

    axs[2].plot(res["omega"], res["phase"], color="tab:orange")
    axs[2].set_title("DTFT Phase Spectrum <X(e^jw)")
    axs[2].set_xlabel("Angular Frequency w (rad/sample)")
    axs[2].set_ylabel("Phase (radians)")
    axs[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()