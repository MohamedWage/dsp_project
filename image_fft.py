import cv2
import matplotlib.pyplot as plt
import numpy as np
from utils_data import ensure_sample_data


def load_grayscale_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return img.astype(np.float64)


def compute_2d_spectrum(img):
    F = np.fft.fft2(img)
    F_shift = np.fft.fftshift(F)
    mag_spectrum = 20.0 * np.log(np.abs(F_shift) + 1.0)
    return F_shift, mag_spectrum


def create_circular_masks(shape, cutoff_radius=35):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U ** 2 + V ** 2)

    lpf_mask = (D <= cutoff_radius).astype(np.float64)
    hpf_mask = (D > cutoff_radius).astype(np.float64)
    return lpf_mask, hpf_mask


def apply_frequency_mask(F_shift, mask):
    F_filtered = F_shift * mask
    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(F_filtered)))
    return np.clip(img_back, 0, 255)


def run_image_fft(image_path=None, cutoff_radius=35):
    if image_path is None:
        _, image_path = ensure_sample_data()

    img = load_grayscale_image(image_path)
    F_shift, mag_spectrum = compute_2d_spectrum(img)
    lpf_mask, hpf_mask = create_circular_masks(img.shape, cutoff_radius=cutoff_radius)

    img_lpf = apply_frequency_mask(F_shift, lpf_mask)
    img_hpf = apply_frequency_mask(F_shift, hpf_mask)

    return {
        "image_path": image_path,
        "img": img,
        "mag_spectrum": mag_spectrum,
        "cutoff_radius": cutoff_radius,
        "lpf_mask": lpf_mask,
        "hpf_mask": hpf_mask,
        "img_lpf": img_lpf,
        "img_hpf": img_hpf,
    }


if __name__ == "__main__":
    res = run_image_fft(cutoff_radius=30)
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    imgs = [res["img"], res["mag_spectrum"], res["lpf_mask"], res["img_lpf"], res["hpf_mask"], res["img_hpf"]]
    titles = ["Original", "2D Spectrum", "LPF Mask", "LPF Output", "HPF Mask", "HPF Output"]
    xlabels = ["Column (y)", "Horizontal Freq (v)", "Horizontal Freq (v)", "Column (y)", "Horizontal Freq (v)", "Column (y)"]
    ylabels = ["Row (x)", "Vertical Freq (u)", "Vertical Freq (u)", "Row (x)", "Vertical Freq (u)", "Row (x)"]

    for ax, im, t, xl, yl in zip(axs.flat, imgs, titles, xlabels, ylabels):
        ax.imshow(im, cmap="gray")
        ax.set_title(t)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)

    plt.tight_layout()
    plt.show()