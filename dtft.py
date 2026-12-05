import numpy as np


def generate_math_signal(N=64, fs=1000.0, f1=50.0, a1=1.0, f2=180.0, a2=0.7, noise_std=0.25, seed=42):
    rng = np.random.default_rng(seed)
    n = np.arange(N)
    t = n / fs
    s1 = a1 * np.sin(2 * np.pi * f1 * t)
    s2 = a2 * np.cos(2 * np.pi * f2 * t)
    noise = rng.normal(0.0, noise_std, size=N)
    return n, s1 + s2 + noise


def compute_dtft_manual(x, num_freqs=512):
    N = len(x)
    omega = np.linspace(-np.pi, np.pi, num_freqs)
    X = np.zeros(num_freqs, dtype=np.complex128)

    for k, w in enumerate(omega):
        acc = 0.0 + 0.0j
        for n in range(N):
            acc += x[n] * np.exp(-1j * w * n)
        X[k] = acc

    return omega, np.abs(X), np.angle(X)


def run_dtft(N=64, fs=1000.0, f1=50.0, f2=180.0, noise_std=0.25, num_freqs=512):
    n, x = generate_math_signal(N=N, fs=fs, f1=f1, f2=f2, noise_std=noise_std)
    omega, mag, phase = compute_dtft_manual(x, num_freqs=num_freqs)
    return {"n": n, "x": x, "omega": omega, "magnitude": mag, "phase": phase}