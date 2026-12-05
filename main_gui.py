import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from dtft import run_dtft
from convolution import run_conv
from audio_analysis import run_audio_analysis
from audio_filtering import run_audio_filtering
from image_fft import run_image_fft
from image_denoising import run_image_denoising
from utils_data import ensure_sample_data


class MultiDomainDSPGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Multi-Domain DSP Studio")
        self.geometry("1340x860")
        self.minsize(1120, 740)

        self.wav_path, self.img_path = ensure_sample_data()
        self.wav_var = tk.StringVar(value=self.wav_path)
        self.img_var = tk.StringVar(value=self.img_path)
        self.tabs = {}

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Hdr.TFrame", background="#1e293b")
        style.configure("HdrTitle.TLabel", background="#1e293b", foreground="#f8fafc", font=("Segoe UI", 13, "bold"))
        style.configure("HdrSub.TLabel", background="#1e293b", foreground="#cbd5e1", font=("Segoe UI", 9))
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=[12, 6])
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

        hdr = ttk.Frame(self, style="Hdr.TFrame", padding=(14, 10))
        hdr.pack(fill="x")
        tbox = ttk.Frame(hdr, style="Hdr.TFrame")
        tbox.pack(side="left", fill="x", expand=True)
        ttk.Label(tbox, text="Multi-Domain DSP Studio", style="HdrTitle.TLabel").pack(anchor="w")
        ttk.Label(tbox, text="DTFT | LSI Convolution & Diff Eq | Audio Analysis | Notch Filter | 2D FFT | Image Denoising", style="HdrSub.TLabel").pack(anchor="w")
        ttk.Button(hdr, text="Run All 6 Modules", style="Accent.TButton", command=lambda: self.run_all(False)).pack(side="right")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)

        specs = [
            ("DTFT", "1. Math & DTFT", [("N", "Samples (N):", 64), ("fs", "fs (Hz):", 1000), ("f1", "f1 (Hz):", 50), ("f2", "f2 (Hz):", 180), ("noise_std", "Noise Std:", 0.25), ("num_freqs", "Grid Points:", 512)], self._t1, None),
            ("Conv", "2. Conv & Diff Eq", [("N", "Length (N):", 80), ("M", "Window (M):", 5), ("alpha", "Alpha:", 0.85)], self._t2, None),
            ("Audio", "3. Audio Analysis", [("f_hum", "Hum Freq (Hz):", 60.0), ("hum_amp", "Hum Amp:", 0.25)], self._t3, "wav"),
            ("Notch", "4. Audio Notch", [("f_hum", "Target Freq (Hz):", 60.0), ("r", "Radius r:", 0.985), ("output_wav", "Output WAV:", "filtered_output.wav")], self._t4, None),
            ("2D FFT", "5. 2D FFT & Masks", [("cutoff_radius", "Cutoff R (px):", 35)], self._t5, "img"),
            ("Denoise", "6. Image Denoising", [("u0", "Freq u0:", 25), ("v0", "Freq v0:", 25), ("amp", "Noise Amp:", 45.0), ("notch_radius", "Notch Radius:", 5)], self._t6, None),
        ]
        for key, label, fields, fn, browse in specs:
            self._add_tab(key, label, fields, fn, browse)

        self.run_all(True)

    def _add_tab(self, key, label, fields, fn, browse):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text=label)
        pw = ttk.PanedWindow(tab, orient="horizontal")
        pw.pack(fill="both", expand=True)

        left = ttk.Frame(pw, padding=10, width=320)
        right = ttk.Frame(pw, padding=6)
        pw.add(left, weight=0)
        pw.add(right, weight=1)

        fig = Figure(figsize=(8.5, 6.2), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=right)
        NavigationToolbar2Tk(canvas, right).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        ttk.Label(left, text=label, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
        if browse == "wav":
            ttk.Button(left, text="Browse WAV...", command=self._pick_wav).pack(fill="x", pady=2)
            ttk.Label(left, textvariable=self.wav_var, wraplength=285).pack(anchor="w", pady=(0, 6))
        elif browse == "img":
            ttk.Button(left, text="Browse Image...", command=self._pick_img).pack(fill="x", pady=2)
            ttk.Label(left, textvariable=self.img_var, wraplength=285).pack(anchor="w", pady=(0, 6))

        vars_d = {}
        for k, lbl, val in fields:
            row = ttk.Frame(left)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=lbl, width=20).pack(side="left")
            v = tk.StringVar(value=str(val))
            ttk.Entry(row, textvariable=v, width=14).pack(side="right", fill="x", expand=True)
            vars_d[k] = v

        ttk.Button(left, text=f"Run {key}", style="Accent.TButton", command=lambda k=key: self.exec_one(k)).pack(fill="x", pady=8)
        log = tk.Text(left, height=10, width=36, wrap="word", font=("Consolas", 9), bg="#f8fafc", state="disabled")
        log.pack(fill="both", expand=True)
        self.tabs[key] = {"vars": vars_d, "fig": fig, "canvas": canvas, "log": log, "fn": fn}

    def _pick_wav(self):
        p = filedialog.askopenfilename(filetypes=[("WAV Files", "*.wav"), ("All Files", "*.*")])
        if p:
            self.wav_var.set(p)
            self.exec_one("Audio")
            self.exec_one("Notch")

    def _pick_img(self):
        p = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.tif"), ("All Files", "*.*")])
        if p:
            self.img_var.set(p)
            self.exec_one("2D FFT")
            self.exec_one("Denoise")

    def _check(self, cond, msg):
        if not cond:
            raise ValueError(msg)

    def _grid6(self, fig, imgs, titles):
        fig.clear()
        xls = ["Column (y)", "Horizontal Freq (v)", "Horizontal Freq (v)", "Column (y)", "Horizontal Freq (v)", "Column (y)"]
        yls = ["Row (x)", "Vertical Freq (u)", "Vertical Freq (u)", "Row (x)", "Vertical Freq (u)", "Row (x)"]
        for i, (im, t, xl, yl) in enumerate(zip(imgs, titles, xls, yls), 1):
            ax = fig.add_subplot(2, 3, i)
            ax.imshow(im, cmap="gray")
            ax.set(title=t, xlabel=xl, ylabel=yl)
        fig.tight_layout()

    def _t1(self, v, fig):
        N, fs, f1, f2 = int(v["N"].get()), float(v["fs"].get()), float(v["f1"].get()), float(v["f2"].get())
        noise_std, num_freqs = float(v["noise_std"].get()), int(v["num_freqs"].get())
        self._check(N >= 4, "Samples (N) must be at least 4 to form a meaningful discrete signal.")
        self._check(fs > 0, "Sampling rate (fs) must be greater than 0 Hz.")
        self._check(0 <= f1 < fs / 2 and 0 <= f2 < fs / 2, f"Frequencies f1 and f2 must be below Nyquist frequency ({fs / 2} Hz) to avoid aliasing.")
        self._check(noise_std >= 0, "Gaussian noise standard deviation cannot be negative.")
        self._check(num_freqs >= 16, "DTFT grid points must be at least 16 for a smooth frequency curve.")

        res = run_dtft(N, fs, f1, f2, noise_std, num_freqs)
        fig.clear()
        ax1, ax2, ax3 = [fig.add_subplot(3, 1, i) for i in range(1, 4)]
        ax1.stem(res["n"], res["x"], basefmt=" ")
        ax1.set(title="Signal x[n]", xlabel="Sample Index (n)", ylabel="Amplitude x[n]")
        ax2.plot(res["omega"], res["magnitude"], color="#1d4ed8")
        ax2.set(title="DTFT Magnitude", xlabel="Angular Freq w (rad/sample)", ylabel="|X(e^jw)|")
        ax3.plot(res["omega"], res["phase"], color="#d97706")
        ax3.set(title="DTFT Phase", xlabel="Angular Freq w (rad/sample)", ylabel="Phase (rad)")
        for ax in (ax1, ax2, ax3):
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"Max |X(e^jw)| = {np.max(res['magnitude']):.2f}"

    def _t2(self, v, fig):
        N, M, alpha = int(v["N"].get()), int(v["M"].get()), float(v["alpha"].get())
        self._check(N >= 4, "Signal length (N) must be at least 4.")
        self._check(1 <= M <= N, "Moving average window (M) must be between 1 and signal length N.")
        self._check(0.0 <= alpha < 1.0, "Alpha must be in [0, 1) so the first-order difference equation remains stable.")

        res = run_conv(N, M, alpha)
        fig.clear()
        ax1, ax2, ax3 = [fig.add_subplot(3, 1, i) for i in range(1, 4)]
        ax1.plot(res["n"], res["x"], label="x[n]", alpha=0.65)
        ax1.plot(np.arange(len(res["y_ma"])), res["y_ma"], label=f"MA (M={M})", lw=2)
        ax1.set(title="Moving Average", xlabel="Sample Index (n)", ylabel="Amplitude")
        ax2.plot(res["y_ma"], "o-", ms=3.5, label="Time Conv")
        ax2.plot(res["y_freq_padded"], "x--", ms=4.5, label="FFT Conv")
        ax2.set(title=f"Error = {res['max_abs_error']:.2e}", xlabel="Sample Index (n)", ylabel="y[n]")
        ax3.plot(res["n"], res["x"], label="x[n]", alpha=0.6)
        ax3.plot(res["n"], res["y_diff"], color="#15803d", lw=2, label=f"Diff Eq (a={alpha})")
        ax3.set(title="Difference Equation", xlabel="Sample Index (n)", ylabel="Amplitude")
        for ax in (ax1, ax2, ax3):
            ax.legend()
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"Linear Len: {N+M-1}\nFFT Error: {res['max_abs_error']:.3e}"

    def _t3(self, v, fig):
        f_hum, amp = float(v["f_hum"].get()), float(v["hum_amp"].get())
        self._check(os.path.exists(self.wav_var.get()), "Selected WAV file does not exist.")
        self._check(f_hum > 0, "Interference frequency must be greater than 0 Hz.")
        self._check(amp >= 0, "Interference amplitude cannot be negative.")

        res = run_audio_analysis(self.wav_var.get(), f_hum, amp)
        self._check(f_hum < res["nyquist_freq"], f"Hum frequency ({f_hum} Hz) must be below Nyquist ({res['nyquist_freq']} Hz).")

        fig.clear()
        ax1, ax2, ax3, ax4 = [fig.add_subplot(2, 2, i) for i in range(1, 5)]
        s = min(len(res["t"]), int(0.1 * res["fs"]))
        z = res["freqs"] <= 800
        ax1.plot(res["t"][:s], res["clean_audio"][:s], color="#0284c7")
        ax1.set(title="Clean Audio", xlabel="Time (s)", ylabel="Amplitude")
        ax2.plot(res["t"][:s], res["noisy_audio"][:s], color="#dc2626")
        ax2.set(title=f"Noisy (+{f_hum} Hz)", xlabel="Time (s)", ylabel="Amplitude")
        ax3.plot(res["freqs"][z], res["mag_clean"][z], color="#0284c7")
        ax3.set(title="Clean Spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude")
        ax4.plot(res["freqs"][z], res["mag_noisy"][z], color="#dc2626")
        ax4.axvline(res["detected_freq"], color="k", ls="--", label=f"{res['detected_freq']:.1f} Hz")
        ax4.set(title="Noisy Spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude")
        ax4.legend()
        for ax in (ax1, ax2, ax3, ax4):
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"fs={res['fs']} Hz | Nyquist={res['nyquist_freq']} Hz\nDetected={res['detected_freq']:.2f} Hz"

    def _t4(self, v, fig):
        f_hum, r = float(v["f_hum"].get()), float(v["r"].get())
        out_wav = v["output_wav"].get().strip()
        amp = float(self.tabs["Audio"]["vars"]["hum_amp"].get())

        self._check(os.path.exists(self.wav_var.get()), "Selected WAV file does not exist.")
        self._check(bool(out_wav), "Output WAV filename cannot be empty.")
        if not out_wav.lower().endswith(".wav"):
            out_wav += ".wav"
            v["output_wav"].set(out_wav)

        self._check(f_hum > 0, "Notch target frequency must be greater than 0 Hz.")
        self._check(0.0 < r < 1.0, "Pole radius r must be strictly between 0 and 1 (e.g., 0.985) to keep the IIR filter stable.")

        res = run_audio_filtering(self.wav_var.get(), f_hum, amp, r, out_wav)
        fig.clear()
        ax1, ax2, ax3 = fig.add_subplot(2, 2, (1, 2)), fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)
        z = res["freqs"] <= 500
        ax1.plot(res["freqs"][z], res["mag_noisy"][z], color="#dc2626", alpha=0.75, label="Before")
        ax1.plot(res["freqs"][z], res["mag_filtered"][z], color="#16a34a", label="After")
        ax1.set(title=f"Attenuation: {res['attenuation_db']:.1f} dB", xlabel="Frequency (Hz)", ylabel="Magnitude")
        ax1.legend()
        s = min(len(res["t"]), int(0.08 * res["fs"]))
        ax2.plot(res["t"][:s], res["noisy_audio"][:s], color="#dc2626", alpha=0.5, label="Before")
        ax2.plot(res["t"][:s], res["filtered_audio"][:s], color="#16a34a", label="After")
        ax2.set(title="Time Domain", xlabel="Time (s)", ylabel="Amplitude")
        ax2.legend()
        th = np.linspace(0, 2 * np.pi, 300)
        ax3.plot(np.cos(th), np.sin(th), "k--", alpha=0.4)
        ax3.scatter(np.real(res["zeros"]), np.imag(res["zeros"]), s=70, facecolors="none", edgecolors="b", lw=2, label="Zeros")
        ax3.scatter(np.real(res["poles"]), np.imag(res["poles"]), s=70, marker="x", color="r", lw=2, label="Poles")
        ax3.set(title="Pole-Zero Plot", xlabel="Real", ylabel="Imaginary", aspect="equal")
        ax3.legend(fontsize=8)
        for ax in (ax1, ax2, ax3):
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"Stable: {res['is_stable']}\nAttenuation: {res['attenuation_db']:.2f} dB\nSaved: {os.path.basename(res['saved_path'])}"

    def _t5(self, v, fig):
        r = float(v["cutoff_radius"].get())
        self._check(os.path.exists(self.img_var.get()), "Selected image file does not exist.")
        self._check(r > 0, "Cutoff radius R must be greater than 0 pixels.")

        res = run_image_fft(self.img_var.get(), r)
        self._grid6(fig, [res["img"], res["mag_spectrum"], res["lpf_mask"], res["img_lpf"], res["hpf_mask"], res["img_hpf"]], ["Original", "2D Spectrum", f"LPF (R={r})", "LPF Out", f"HPF (R={r})", "HPF Out"])
        return f"Cutoff R: {r} px"

    def _t6(self, v, fig):
        u0, v0 = int(v["u0"].get()), int(v["v0"].get())
        amp, rad = float(v["amp"].get()), float(v["notch_radius"].get())
        self._check(os.path.exists(self.img_var.get()), "Selected image file does not exist.")
        self._check(amp >= 0, "Sinusoidal noise amplitude cannot be negative.")
        self._check(rad > 0, "Notch reject radius must be greater than 0.")

        res = run_image_denoising(self.img_var.get(), u0, v0, amp, rad)
        h, w = res["orig_img"].shape
        self._check(abs(u0) < h // 2 and abs(v0) < w // 2, f"Periodic frequencies (u0, v0) must be within ({h // 2 - 1}, {w // 2 - 1}) for this image size.")

        self._grid6(fig, [res["orig_img"], res["noisy_img"], res["restored_img"], res["noisy_spectrum"], res["notch_mask"], res["restored_spectrum"]], ["Original", f"Noisy ({res['psnr_noisy']:.1f} dB)", f"Restored ({res['psnr_restored']:.1f} dB)", "Noisy Spec", "Notch Mask", "Restored Spec"])
        return f"Noisy -> MSE: {res['mse_noisy']:.2f}, PSNR: {res['psnr_noisy']:.2f} dB\nRestored -> MSE: {res['mse_restored']:.2f}, PSNR: {res['psnr_restored']:.2f} dB"

    def exec_one(self, key):
        t = self.tabs[key]
        try:
            msg = t["fn"](t["vars"], t["fig"])
            t["canvas"].draw()
            t["log"].config(state="normal")
            t["log"].delete("1.0", "end")
            t["log"].insert("1.0", msg)
            t["log"].config(state="disabled")
        except Exception as e:
            messagebox.showerror(f"{key} Error", str(e))

    def run_all(self, silent=False):
        for k in self.tabs:
            self.exec_one(k)
        if not silent:
            messagebox.showinfo("Done", "All 6 modules ran successfully!")


if __name__ == "__main__":
    MultiDomainDSPGUI().mainloop()