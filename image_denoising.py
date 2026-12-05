import matplotlib.pyplot as plt
import numpy as np
from image_fft import apply_frequency_mask, compute_2d_spectrum, load_grayscale_image
from utils_data import ensure_sample_data


def add_periodic_sinusoidal_noise(img, u0=25, v0=25, amp=45.0):
    M, N = img.shape
    x = np.arange(M)
    y = np.arange(N)
    X, Y = np.meshgrid(x, y, indexing="ij")
    noise = amp * np.sin(2.0 * np.pi * (u0 * X / float(M) + v0 * Y / float(N)))
    noisy_img = np.clip(img + noise, 0, 255)
    return noisy_img, noise


def create_2d_notch_reject_mask(shape, u0=25, v0=25, notch_radius=5):
    M, N = shape
    crow, ccol = M // 2, N // 2
    u = np.arange(M)
    v = np.arange(N)
    U, V = np.meshgrid(u, v, indexing="ij")

    p1 = (crow + u0, ccol + v0)
    p2 = (crow - u0, ccol - v0)

    D1 = np.sqrt((U - p1[0]) ** 2 + (V - p1[1]) ** 2)
    D2 = np.sqrt((U - p2[0]) ** 2 + (V - p2[1]) ** 2)

    mask = np.ones((M, N), dtype=np.float64)
    mask[(D1 <= notch_radius) | (D2 <= notch_radius)] = 0.0
    return mask


def compute_mse_psnr(original, test_img):
    mse = float(np.mean((original.astype(np.float64) - test_img.astype(np.float64)) ** 2))
    if mse < 1e-12:
        psnr = float("inf")
    else:
        psnr = float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def run_image_denoising(image_path=None, u0=25, v0=25, amp=45.0, notch_radius=5):
    if image_path is None:
        _, image_path = ensure_sample_data()

    orig_img = load_grayscale_image(image_path)
    noisy_img, _ = add_periodic_sinusoidal_noise(orig_img, u0=u0, v0=v0, amp=amp)

    F_shift_noisy, noisy_spectrum = compute_2d_spectrum(noisy_img)
    notch_mask = create_2d_notch_reject_mask(orig_img.shape, u0=u0, v0=v0, notch_radius=notch_radius)

    restored_img = apply_frequency_mask(F_shift_noisy, notch_mask)
    _, restored_spectrum = compute_2d_spectrum(restored_img)

    mse_noisy, psnr_noisy = compute_mse_psnr(orig_img, noisy_img)
    mse_restored, psnr_restored = compute_mse_psnr(orig_img, restored_img)

    return {
        "image_path": image_path,
        "orig_img": orig_img,
        "noisy_img": noisy_img,
        "restored_img": restored_img,
        "noisy_spectrum": noisy_spectrum,
        "notch_mask": notch_mask,
        "restored_spectrum": restored_spectrum,
        "u0": u0,
        "v0": v0,
        "amp": amp,
        "notch_radius": notch_radius,
        "mse_noisy": mse_noisy,
        "psnr_noisy": psnr_noisy,
        "mse_restored": mse_restored,
        "psnr_restored": psnr_restored,
    }


if __name__ == "__main__":
    res = run_image_denoising()
    print(f"Noisy    -> MSE: {res['mse_noisy']:.2f}, PSNR: {res['psnr_noisy']:.2f} dB")
    print(f"Restored -> MSE: {res['mse_restored']:.2f}, PSNR: {res['psnr_restored']:.2f} dB")
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    imgs = [
        res["orig_img"], res["noisy_img"], res["restored_img"],
        res["noisy_spectrum"], res["notch_mask"], res["restored_spectrum"],
    ]
    titles = [
        "Original", f"Noisy ({res['psnr_noisy']:.1f} dB)", f"Restored ({res['psnr_restored']:.1f} dB)",
        "Noisy Spectrum", "Notch Mask", "Restored Spectrum",
    ]
    xlabels = ["Column (y)", "Column (y)", "Column (y)", "Horizontal Freq (v)", "Horizontal Freq (v)", "Horizontal Freq (v)"]
    ylabels = ["Row (x)", "Row (x)", "Row (x)", "Vertical Freq (u)", "Vertical Freq (u)", "Vertical Freq (u)"]

    for ax, im, t, xl, yl in zip(axs.flat, imgs, titles, xlabels, ylabels):
        ax.imshow(im, cmap="gray")
        ax.set_title(t)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)

    plt.tight_layout()
    plt.show()