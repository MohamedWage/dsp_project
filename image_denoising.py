import numpy as np
from image_fft import apply_frequency_mask, compute_2d_spectrum, load_grayscale_image
from utils_data import ensure_sample_data


def add_periodic_sinusoidal_noise(img, u0=25, v0=25, amp=45.0):
    M, N = img.shape
    X, Y = np.meshgrid(np.arange(M), np.arange(N), indexing="ij")
    noise = amp * np.sin(2.0 * np.pi * (u0 * X / float(M) + v0 * Y / float(N)))
    return np.clip(img + noise, 0, 255)


def create_2d_notch_reject_mask(shape, u0=25, v0=25, notch_radius=5):
    M, N = shape
    crow, ccol = M // 2, N // 2
    U, V = np.meshgrid(np.arange(M), np.arange(N), indexing="ij")
    D1 = np.sqrt((U - (crow + u0)) ** 2 + (V - (ccol + v0)) ** 2)
    D2 = np.sqrt((U - (crow - u0)) ** 2 + (V - (ccol - v0)) ** 2)
    mask = np.ones((M, N), dtype=np.float64)
    mask[(D1 <= notch_radius) | (D2 <= notch_radius)] = 0.0
    return mask


def compute_mse_psnr(original, test_img):
    mse = float(np.mean((original.astype(np.float64) - test_img.astype(np.float64)) ** 2))
    psnr = float("inf") if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def run_image_denoising(image_path=None, u0=25, v0=25, amp=45.0, notch_radius=5):
    if image_path is None:
        _, image_path = ensure_sample_data()
    orig = load_grayscale_image(image_path)
    noisy = add_periodic_sinusoidal_noise(orig, u0=u0, v0=v0, amp=amp)
    F_shift_noisy, noisy_spec = compute_2d_spectrum(noisy)
    mask = create_2d_notch_reject_mask(orig.shape, u0=u0, v0=v0, notch_radius=notch_radius)
    restored = apply_frequency_mask(F_shift_noisy, mask)
    _, restored_spec = compute_2d_spectrum(restored)

    mse_noisy, psnr_noisy = compute_mse_psnr(orig, noisy)
    mse_restored, psnr_restored = compute_mse_psnr(orig, restored)

    return {
        "orig_img": orig,
        "noisy_img": noisy,
        "restored_img": restored,
        "noisy_spectrum": noisy_spec,
        "notch_mask": mask,
        "restored_spectrum": restored_spec,
        "mse_noisy": mse_noisy,
        "psnr_noisy": psnr_noisy,
        "mse_restored": mse_restored,
        "psnr_restored": psnr_restored,
    }