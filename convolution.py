import matplotlib.pyplot as plt
import numpy as np
from dtft import generate_math_signal


def moving_average_linear_conv(x, M=5):
    h = np.ones(M, dtype=np.float64) / M
    y_conv = np.convolve(x, h, mode="full")
    return h, y_conv


def compare_time_vs_freq_conv(x, h):
    L_linear = len(x) + len(h) - 1
    y_time = np.convolve(x, h, mode="full")

    X_pad = np.fft.fft(x, n=L_linear)
    H_pad = np.fft.fft(h, n=L_linear)
    y_freq_padded = np.real(np.fft.ifft(X_pad * H_pad))

    N_circ = max(len(x), len(h))
    y_circular = np.real(np.fft.ifft(np.fft.fft(x, n=N_circ) * np.fft.fft(h, n=N_circ)))

    max_abs_error = float(np.max(np.abs(y_time - y_freq_padded)))
    return {
        "y_time": y_time,
        "y_freq_padded": y_freq_padded,
        "y_circular": y_circular,
        "L_linear": L_linear,
        "max_abs_error": max_abs_error,
    }


def first_order_difference_eq(x, alpha=0.85):
    N = len(x)
    y = np.zeros(N, dtype=np.float64)
    prev_y = 0.0
    for n in range(N):
        y[n] = (1.0 - alpha) * x[n] + alpha * prev_y
        prev_y = y[n]
    return y


def run_conv(N=80, M=5, alpha=0.85):
    n, t, x, _ = generate_math_signal(N=N, fs=1000.0, f1=40.0, f2=220.0, noise_std=0.35)
    h, y_ma = moving_average_linear_conv(x, M=M)
    comp = compare_time_vs_freq_conv(x, h)
    y_diff = first_order_difference_eq(x, alpha=alpha)

    return {
        "n": n,
        "x": x,
        "h": h,
        "M": M,
        "alpha": alpha,
        "y_ma": y_ma,
        "y_freq_padded": comp["y_freq_padded"],
        "y_circular": comp["y_circular"],
        "max_abs_error": comp["max_abs_error"],
        "y_diff": y_diff,
    }


if __name__ == "__main__":
    res = run_conv()
    print(f"Max error: {res['max_abs_error']:.2e}")
    fig, axs = plt.subplots(3, 1, figsize=(9, 8))

    axs[0].plot(res["n"], res["x"], label="Input x[n]", alpha=0.7)
    axs[0].plot(np.arange(len(res["y_ma"])), res["y_ma"], label=f"Moving Avg (M={res['M']})")
    axs[0].set_title("Moving Average Linear Convolution")
    axs[0].set_xlabel("Sample Index (n)")
    axs[0].set_ylabel("Amplitude")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(res["y_ma"], "o-", label="Time Conv")
    axs[1].plot(res["y_freq_padded"], "x--", label="Zero-Padded FFT")
    axs[1].set_title(f"Time vs Frequency Convolution (Error = {res['max_abs_error']:.2e})")
    axs[1].set_xlabel("Sample Index (n)")
    axs[1].set_ylabel("Output Amplitude y[n]")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    axs[2].plot(res["n"], res["x"], label="Input x[n]", alpha=0.6)
    axs[2].plot(res["n"], res["y_diff"], label=f"Diff Eq (alpha={res['alpha']})", color="tab:green")
    axs[2].set_title("First-Order IIR Difference Equation Output")
    axs[2].set_xlabel("Sample Index (n)")
    axs[2].set_ylabel("Amplitude")
    axs[2].legend()
    axs[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()