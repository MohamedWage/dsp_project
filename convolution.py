import numpy as np
from dtft import generate_math_signal


def moving_average_linear_conv(x, M=5):
    h = np.ones(M, dtype=np.float64) / M
    return h, np.convolve(x, h, mode="full")


def compare_time_vs_freq_conv(x, h):
    L = len(x) + len(h) - 1
    y_time = np.convolve(x, h, mode="full")
    y_freq = np.real(np.fft.ifft(np.fft.fft(x, n=L) * np.fft.fft(h, n=L)))
    return y_freq, float(np.max(np.abs(y_time - y_freq)))


def first_order_difference_eq(x, alpha=0.85):
    y = np.zeros(len(x), dtype=np.float64)
    prev = 0.0
    for n, xn in enumerate(x):
        prev = (1.0 - alpha) * xn + alpha * prev
        y[n] = prev
    return y


def run_conv(N=80, M=5, alpha=0.85):
    n, x = generate_math_signal(N=N, fs=1000.0, f1=40.0, f2=220.0, noise_std=0.35)
    h, y_ma = moving_average_linear_conv(x, M=M)
    y_freq, err = compare_time_vs_freq_conv(x, h)
    return {
        "n": n,
        "x": x,
        "y_ma": y_ma,
        "y_freq_padded": y_freq,
        "max_abs_error": err,
        "y_diff": first_order_difference_eq(x, alpha=alpha),
    }