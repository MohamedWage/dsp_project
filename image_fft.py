import cv2
import numpy as np
from utils_data import ensure_sample_data


def load_grayscale_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return img.astype(np.float64)


def compute_2d_spectrum(img):
    F_shift = np.fft.fftshift(np.fft.fft2(img))
    return F_shift, 20.0 * np.log(np.abs(F_shift) + 1.0)


def create_circular_masks(shape, cutoff_radius=35):
    rows, cols = shape
    U, V = np.meshgrid(np.arange(rows) - rows // 2, np.arange(cols) - cols // 2, indexing="ij")
    D = np.sqrt(U ** 2 + V ** 2)
    return (D <= cutoff_radius).astype(np.float64), (D > cutoff_radius).astype(np.float64)


def apply_frequency_mask(F_shift, mask):
    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(F_shift * mask)))
    return np.clip(img_back, 0, 255)


def run_image_fft(image_path=None, cutoff_radius=35):
    if image_path is None:
        _, image_path = ensure_sample_data()
    img = load_grayscale_image(image_path)
    F_shift, mag_spectrum = compute_2d_spectrum(img)
    lpf_mask, hpf_mask = create_circular_masks(img.shape, cutoff_radius=cutoff_radius)
    return {
        "image_path": image_path,
        "img": img,
        "mag_spectrum": mag_spectrum,
        "lpf_mask": lpf_mask,
        "hpf_mask": hpf_mask,
        "img_lpf": apply_frequency_mask(F_shift, lpf_mask),
        "img_hpf": apply_frequency_mask(F_shift, hpf_mask),
    }