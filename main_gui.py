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
        self.title("Multi-Domain DSP Studio - Complete Project GUI")
        self.geometry("1340x860")
        self.minsize(1120, 740)

        self.default_wav, self.default_img = ensure_sample_data()
        self.current_wav = tk.StringVar(value=self.default_wav)
        self.current_img = tk.StringVar(value=self.default_img)
        self.tabs = {}

        self._setup_styles()
        self._build_header()
        self._build_all_tabs()
        self.run_all_modules(silent=True)

    def _setup_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Header.TFrame", background="#1e293b")
        style.configure("Header.TLabel", background="#1e293b", foreground="#f8fafc", font=("Segoe UI", 13, "bold"))
        style.configure("SubHeader.TLabel", background="#1e293b", foreground="#cbd5e1", font=("Segoe UI", 9))
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=[12, 6])
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

    def _build_header(self):
        header = ttk.Frame(self, style="Header.TFrame", padding=(14, 10))
        header.pack(fill="x")

        title_box = ttk.Frame(header, style="Header.TFrame")
        title_box.pack(side="left", fill="x", expand=True)
        ttk.Label(title_box, text="Multi-Domain Digital Signal Processing (DSP) Studio", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            title_box,
            text="Unified GUI Controller: Math & DTFT | Convolution & Diff Eq | Audio Analysis | Notch Filter | 2D FFT | Image Denoising",
            style="SubHeader.TLabel",
        ).pack(anchor="w")

        ttk.Button(header, text="Run All 6 Modules", style="Accent.TButton", command=lambda: self.run_all_modules(silent=False)).pack(side="right")

    def _make_tab(self, title, tab_label, heading, fields, runner, browse_kind=None):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=tab_label)

        paned = ttk.PanedWindow(frame, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left = ttk.Frame(paned, padding=10, width=330)
        right = ttk.Frame(paned, padding=6)
        paned.add(left, weight=0)
        paned.add(right, weight=1)

        fig = Figure(figsize=(8.5, 6.2), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=right)
        NavigationToolbar2Tk(canvas, right).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        ttk.Label(left, text=heading, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))

        if browse_kind == "wav":
            ttk.Button(left, text="Browse Custom WAV File...", command=self._browse_wav).pack(fill="x", pady=3)
            ttk.Label(left, textvariable=self.current_wav, wraplength=290).pack(anchor="w", pady=(0, 6))
        elif browse_kind == "img":
            ttk.Button(left, text="Browse Custom Image...", command=self._browse_img).pack(fill="x", pady=3)
            ttk.Label(left, textvariable=self.current_img, wraplength=290).pack(anchor="w", pady=(0, 6))

        vars_map = {}
        for key, label, default in fields:
            row = ttk.Frame(left)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=label, width=22).pack(side="left")
            var = tk.StringVar(value=str(default))
            ttk.Entry(row, textvariable=var, width=14).pack(side="right", fill="x", expand=True)
            vars_map[key] = var

        ttk.Button(left, text=f"Run {title}", style="Accent.TButton", command=lambda k=title: self.exec_tab(k)).pack(fill="x", pady=8)
        ttk.Label(left, text="Execution Results:", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(6, 2))
        log = tk.Text(left, height=11, width=38, wrap="word", font=("Consolas", 9), bg="#f8fafc", state="disabled")
        log.pack(fill="both", expand=True)

        self.tabs[title] = {"vars": vars_map, "fig": fig, "canvas": canvas, "log": log, "runner": runner}

    def _build_all_tabs(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)

        self._make_tab("DTFT", "1. Math Signal & DTFT", "Math Signal & Manual DTFT", [
            ("N", "Samples (N):", 64), ("fs", "Sampling Rate fs (Hz):", 1000),
            ("f1", "Sinusoid 1 Freq f1 (Hz):", 50), ("f2", "Sinusoid 2 Freq f2 (Hz):", 180),
            ("noise_std", "Gaussian Noise Std:", 0.25), ("num_freqs", "DTFT Grid Points:", 512),
        ], self._run_t1)

        self._make_tab("Conv & Diff Eq", "2. Convolution & Diff Eq", "Convolution & Diff Equations", [
            ("N", "Signal Length (N):", 80), ("M", "Moving Avg Window (M):", 5),
            ("alpha", "Diff Eq Alpha (0..1):", 0.85),
        ], self._run_t2)

        self._make_tab("Audio Analysis", "3. Audio Analysis", "Audio Spectrum & Hum", [
            ("f_hum", "Interference Freq (50/60 Hz):", 60.0), ("hum_amp", "Interference Amplitude:", 0.25),
        ], self._run_t3, browse_kind="wav")

        self._make_tab("Notch Filter", "4. Audio Notch Filtering", "2nd-Order IIR Notch Filter", [
            ("f_hum", "Notch Target Freq (Hz):", 60.0), ("r", "Pole Radius r (0.9..0.999):", 0.985),
            ("output_wav", "Output WAV Filename:", "filtered_output.wav"),
        ], self._run_t4)

        self._make_tab("2D FFT", "5. 2D FFT & Image Masks", "2D FFT & Spatial Masks", [
            ("cutoff_radius", "Cutoff Radius R (pixels):", 35),
        ], self._run_t5, browse_kind="img")

        self._make_tab("Image Denoising", "6. Image Denoising & PSNR", "Image Notch Denoising", [
            ("u0", "Periodic Freq u0:", 25), ("v0", "Periodic Freq v0:", 25),
            ("amp", "Sinusoidal Noise Amp:", 45.0), ("notch_radius", "Notch Reject Radius:", 5),
        ], self._run_t6)

    def _set_log(self, widget, text):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.config(state="disabled")

    def _browse_wav(self):
        path = filedialog.askopenfilename(filetypes=[("WAV Audio", "*.wav"), ("All Files", "*.*")])
        if path:
            self.current_wav.set(path)
            self.exec_tab("Audio Analysis")
            self.exec_tab("Notch Filter")

    def _browse_img(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif"), ("All Files", "*.*")])
        if path:
            self.current_img.set(path)
            self.exec_tab("2D FFT")
            self.exec_tab("Image Denoising")

    def _plot_grid6(self, fig, imgs, titles, xlabels, ylabels):
        fig.clear()
        for i, (im, t, xl, yl) in enumerate(zip(imgs, titles, xlabels, ylabels), start=1):
            ax = fig.add_subplot(2, 3, i)
            ax.imshow(im, cmap="gray")
            ax.set_title(t, fontsize=9.5)
            ax.set_xlabel(xl, fontsize=8)
            ax.set_ylabel(yl, fontsize=8)
        fig.tight_layout()

    def _run_t1(self, v, fig):
        N, fs, f1, f2 = int(v["N"].get()), float(v["fs"].get()), float(v["f1"].get()), float(v["f2"].get())
        noise_std, num_freqs = float(v["noise_std"].get()), int(v["num_freqs"].get())
        res = run_dtft(N=N, fs=fs, f1=f1, f2=f2, noise_std=noise_std, num_freqs=num_freqs)
        fig.clear()
        axes = [fig.add_subplot(3, 1, i) for i in range(1, 4)]
        axes[0].stem(res["n"], res["x"], basefmt=" ")
        axes[0].set(title=f"Signal x[n] (f1={f1} Hz, f2={f2} Hz, Noise={noise_std})", xlabel="Sample Index (n)", ylabel="Amplitude x[n]")
        axes[1].plot(res["omega"], res["magnitude"], color="#1d4ed8")
        axes[1].set(title="Manual Loop DTFT Magnitude |X(e^jw)|", xlabel="Angular Frequency w (rad/sample)", ylabel="Magnitude |X(e^jw)|")
        axes[2].plot(res["omega"], res["phase"], color="#d97706")
        axes[2].set(title="Manual Loop DTFT Phase <X(e^jw)", xlabel="Angular Frequency w (rad/sample)", ylabel="Phase (radians)")
        for ax in axes:
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"Samples N={N}, Grid={num_freqs}\nMax |X(e^jw)|={np.max(res['magnitude']):.2f}"

    def _run_t2(self, v, fig):
        N, M, alpha = int(v["N"].get()), int(v["M"].get()), float(v["alpha"].get())
        res = run_conv(N=N, M=M, alpha=alpha)
        fig.clear()
        axes = [fig.add_subplot(3, 1, i) for i in range(1, 4)]
        axes[0].plot(res["n"], res["x"], label="Noisy x[n]", alpha=0.65)
        axes[0].plot(np.arange(len(res["y_ma"])), res["y_ma"], label=f"Moving Avg (M={M})", lw=2)
        axes[0].set(title="Moving Average Linear Convolution", xlabel="Sample Index (n)", ylabel="Amplitude")
        axes[1].plot(res["y_ma"], "o-", markersize=3.5, label="Time Conv")
        axes[1].plot(res["y_freq_padded"], "x--", markersize=4.5, label="Zero-Padded FFT")
        axes[1].set(title=f"Max Error = {res['max_abs_error']:.2e}", xlabel="Sample Index (n)", ylabel="Output Amplitude y[n]")
        axes[2].plot(res["n"], res["x"], label="Input x[n]", alpha=0.6)
        axes[2].plot(res["n"], res["y_diff"], color="#15803d", lw=2, label=f"Diff Eq (a={alpha})")
        axes[2].set(title="First-Order IIR Difference Equation Output", xlabel="Sample Index (n)", ylabel="Amplitude")
        for ax in axes:
            ax.legend()
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"Linear Conv Len: {N+M-1}\nZero-Padded FFT Error: {res['max_abs_error']:.3e}"

    def _run_t3(self, v, fig):
        f_hum, hum_amp = float(v["f_hum"].get()), float(v["hum_amp"].get())
        res = run_audio_analysis(wav_path=self.current_wav.get(), f_hum=f_hum, hum_amp=hum_amp)
        fig.clear()
        axes = [fig.add_subplot(2, 2, i) for i in range(1, 5)]
        max_s = min(len(res["t"]), int(0.1 * res["fs"]))
        zoom = res["freqs"] <= 800
        axes[0].plot(res["t"][:max_s], res["clean_audio"][:max_s], color="#0284c7")
        axes[0].set(title="Clean Audio (0.1s)", xlabel="Time (s)", ylabel="Normalized Amplitude")
        axes[1].plot(res["t"][:max_s], res["noisy_audio"][:max_s], color="#dc2626")
        axes[1].set(title=f"Noisy Audio (+{f_hum} Hz)", xlabel="Time (s)", ylabel="Normalized Amplitude")
        axes[2].plot(res["freqs"][zoom], res["mag_clean"][zoom], color="#0284c7")
        axes[2].set(title="Clean Spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude")
        axes[3].plot(res["freqs"][zoom], res["mag_noisy"][zoom], color="#dc2626")
        axes[3].axvline(res["detected_freq"], color="black", ls="--", label=f"Peak: {res['detected_freq']:.1f} Hz")
        axes[3].set(title="Noisy Spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude")
        axes[3].legend()
        for ax in axes:
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"fs={res['fs']} Hz | Nyquist={res['nyquist_freq']} Hz\nDetected Hum={res['detected_freq']:.2f} Hz"

    def _run_t4(self, v, fig):
        f_hum, r = float(v["f_hum"].get()), float(v["r"].get())
        out_wav = v["output_wav"].get().strip() or "filtered_output.wav"
        hum_amp = float(self.tabs["Audio Analysis"]["vars"]["hum_amp"].get())
        res = run_audio_filtering(wav_path=self.current_wav.get(), f_hum=f_hum, hum_amp=hum_amp, r=r, output_wav=out_wav)
        fig.clear()
        ax1, ax2, ax3 = fig.add_subplot(2, 2, (1, 2)), fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)
        zoom = res["freqs"] <= 500
        ax1.plot(res["freqs"][zoom], res["mag_noisy"][zoom], color="#dc2626", alpha=0.75, label="Before (Noisy)")
        ax1.plot(res["freqs"][zoom], res["mag_filtered"][zoom], color="#16a34a", label="After (Filtered)")
        ax1.set(title=f"Attenuation at {f_hum} Hz: {res['attenuation_db']:.1f} dB", xlabel="Frequency (Hz)", ylabel="Magnitude")
        ax1.legend()

        max_s = min(len(res["t"]), int(0.08 * res["fs"]))
        ax2.plot(res["t"][:max_s], res["noisy_audio"][:max_s], color="#dc2626", alpha=0.5, label="Noisy")
        ax2.plot(res["t"][:max_s], res["filtered_audio"][:max_s], color="#16a34a", label="Filtered")
        ax2.set(title="Time Domain (Before vs After)", xlabel="Time (s)", ylabel="Normalized Amplitude")
        ax2.legend()

        theta = np.linspace(0, 2 * np.pi, 300)
        ax3.plot(np.cos(theta), np.sin(theta), "k--", alpha=0.4)
        ax3.scatter(np.real(res["zeros"]), np.imag(res["zeros"]), s=70, facecolors="none", edgecolors="b", lw=2, label="Zeros")
        ax3.scatter(np.real(res["poles"]), np.imag(res["poles"]), s=70, marker="x", color="r", lw=2, label="Poles")
        ax3.set(title="Z-Plane Pole-Zero Plot", xlabel="Real Part", ylabel="Imaginary Part", aspect="equal")
        ax3.legend(fontsize=8)

        for ax in (ax1, ax2, ax3):
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return f"Stable: {res['is_stable']}\nAttenuation: {res['attenuation_db']:.2f} dB\nSaved: {os.path.basename(res['saved_path'])}"

    def _run_t5(self, v, fig):
        radius = float(v["cutoff_radius"].get())
        res = run_image_fft(image_path=self.current_img.get(), cutoff_radius=radius)
        self._plot_grid6(
            fig,
            [res["img"], res["mag_spectrum"], res["lpf_mask"], res["img_lpf"], res["hpf_mask"], res["img_hpf"]],
            ["Original", "2D Log Spectrum", f"LPF Mask (R={radius})", "LPF Output", f"HPF Mask (R={radius})", "HPF Output"],
            ["Column (y)", "Horizontal Freq (v)", "Horizontal Freq (v)", "Column (y)", "Horizontal Freq (v)", "Column (y)"],
            ["Row (x)", "Vertical Freq (u)", "Vertical Freq (u)", "Row (x)", "Vertical Freq (u)", "Row (x)"],
        )
        return f"Image: {os.path.basename(res['image_path'])}\nCutoff Radius R: {radius} px"

    def _run_t6(self, v, fig):
        u0, v0 = int(v["u0"].get()), int(v["v0"].get())
        amp, rad = float(v["amp"].get()), float(v["notch_radius"].get())
        res = run_image_denoising(image_path=self.current_img.get(), u0=u0, v0=v0, amp=amp, notch_radius=rad)
        self._plot_grid6(
            fig,
            [res["orig_img"], res["noisy_img"], res["restored_img"], res["noisy_spectrum"], res["notch_mask"], res["restored_spectrum"]],
            ["1. Original", f"2. Noisy ({res['psnr_noisy']:.2f} dB)", f"3. Restored ({res['psnr_restored']:.2f} dB)", "Noisy Spectrum", f"Notch Mask ({u0},{v0})", "Restored Spectrum"],
            ["Column (y)", "Column (y)", "Column (y)", "Horizontal Freq (v)", "Horizontal Freq (v)", "Horizontal Freq (v)"],
            ["Row (x)", "Row (x)", "Row (x)", "Vertical Freq (u)", "Vertical Freq (u)", "Vertical Freq (u)"],
        )
        return (
            f"Noisy -> MSE: {res['mse_noisy']:.2f}, PSNR: {res['psnr_noisy']:.2f} dB\n"
            f"Restored -> MSE: {res['mse_restored']:.2f}, PSNR: {res['psnr_restored']:.2f} dB"
        )

    def exec_tab(self, title):
        tab = self.tabs[title]
        try:
            msg = tab["runner"](tab["vars"], tab["fig"])
            tab["canvas"].draw()
            self._set_log(tab["log"], msg)
        except Exception as e:
            messagebox.showerror(f"{title} Error", str(e))

    def run_all_modules(self, silent=False):
        for title in self.tabs:
            self.exec_tab(title)
        if not silent:
            messagebox.showinfo("Success", "All 6 DSP modules ran successfully!")


if __name__ == "__main__":
    MultiDomainDSPGUI().mainloop()