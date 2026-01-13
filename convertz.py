import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.io import loadmat
from scipy import fftpack
from scipy.signal import stft
from scipy.signal.windows import tukey
import pywt


def madev(d, axis=None):
    """Mean absolute deviation."""
    return np.mean(np.abs(d - np.mean(d, axis)), axis)


def wavelet_denoising(x, wavelet='bior3.1', level=1):
    """Wavelet denoising với hard-threshold."""
    coeff = pywt.wavedec(x, wavelet, mode="per")
    sigma = (1 / 0.6745) * madev(coeff[-level])
    uthresh = sigma * np.sqrt(2 * np.log(len(x)))
    coeff[1:] = [pywt.threshold(c, value=uthresh, mode='hard') for c in coeff[1:]]
    return pywt.waverec(coeff, wavelet, mode='per')


def fft_bandpass_filter(x, lowcut_hz, highcut_hz, fs):
    """Bộ lọc thông dải dựa trên FFT."""
    sig_fft = fftpack.fft(x)
    sample_freq = fftpack.fftfreq(len(x), d=1.0 / fs)
    # Loại bỏ tần số nhỏ hơn lowcut hoặc lớn hơn highcut
    mask = (np.abs(sample_freq) >= lowcut_hz) & (np.abs(sample_freq) <= highcut_hz)
    sig_fft[~mask] = 0
    filtered_sig = fftpack.ifft(sig_fft)
    return np.real(filtered_sig)


def convert_ecg_dataset_to_spectrogram(
    input_folder,
    reference_file,
    output_folder,
    fs=300,
    nperseg=2000,          # 213ms
    noverlap=1900,         # 50% overlap
    tukey_alpha=0.25,      # shape parameter
    target_size=(224, 224),
    wavelet_name='bior3.1',
    wavelet_level=1,
    cutoff_hz=None,        # None = không lowpass
    display_freq_max=None, # None = toàn phổ
    dpi=100
):
    print("=== Bắt đầu chuyển đổi dataset ECG ===")

    os.makedirs(output_folder, exist_ok=True)
    ref_df = pd.read_csv(reference_file, header=None, names=["filename", "label"])
    total = len(ref_df)
    window_tukey = tukey(nperseg, alpha=tukey_alpha)

    for index, row in ref_df.iterrows():
        filename, label = row["filename"], row["label"]
        print(f"[{index + 1}/{total}] Xử lý file: {filename}.mat")

        mat_path = os.path.join(input_folder, f"{filename}.mat")
        if not os.path.exists(mat_path):
            print(f" Không tìm thấy file: {mat_path}, bỏ qua.")
            continue

        # =========================
        # B1: Đọc tín hiệu
        # =========================
        mat = loadmat(mat_path)
        signal_ecg = np.asarray(mat["val"][0], dtype=float)

        # Cắt từ 2.5s đến 27.5s (tương ứng với 25s = 7500 mẫu)
        start_sample = int(2.5 * fs)  # 750
        end_sample = int(27.5 * fs)   # 8250

        if len(signal_ecg) >= end_sample:
            signal_ecg = signal_ecg[start_sample:end_sample]
        else:
            print(f" Cảnh báo: Tín hiệu {filename} ngắn hơn 27.5s, bỏ qua.")
            continue

        # =========================
        # B2: Khử nhiễu wavelet
        # =========================
        signal_denoised = wavelet_denoising(
            signal_ecg, wavelet=wavelet_name, level=wavelet_level
        )

        # =========================
        # B3: Bandpass 0.5–20 Hz
        # =========================
        signal_filtered = fft_bandpass_filter(signal_denoised, 0.5, 20, fs)

        # =========================
        # B4: STFT (one-sided)
        # =========================
        f, t, Zxx = stft(
            signal_filtered,
            fs=fs,
            window=window_tukey,
            nperseg=nperseg,
            noverlap=noverlap,
            return_onesided=True
        )
        magnitude = np.abs(Zxx)

        # Giới hạn tần số hiển thị: chỉ giữ 0–20 Hz
        freq_mask = f <= 20
        f = f[freq_mask]
        magnitude = magnitude[freq_mask, :]

        # =========================
        # B5: Chuẩn hóa logarit
        # =========================
        spec_data = np.log1p(magnitude)  # log transform
        vmax = np.percentile(spec_data, 99)  # clip 99%
        spec_data = np.clip(spec_data, 0, vmax)
        min_v, max_v = np.min(spec_data), np.max(spec_data)
        spec_data = (spec_data - min_v) / (max_v - min_v + 1e-8)  # scale [0,1]

        # =========================
        # B6: Vẽ spectrogram bằng matplotlib (grayscale)
        # =========================
        fig_w = target_size[0] / dpi
        fig_h = target_size[1] / dpi
        plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
        plt.axis('off')
        plt.imshow(spec_data, aspect='auto', origin='lower', cmap='gray')
        plt.margins(0, 0)
        plt.gca().set_axis_off()
        plt.subplots_adjust(top=1, bottom=0, right=1, left=0,
                            hspace=0, wspace=0)
        plt.tight_layout(pad=0)

        # Lưu tạm bằng matplotlib
        label_folder = os.path.join(output_folder, str(label))
        os.makedirs(label_folder, exist_ok=True)
        save_path = os.path.join(label_folder, f"{filename}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Mở lại bằng PIL và ép thành grayscale 1 kênh
        img = Image.open(save_path).convert("L")
        img = img.resize(target_size, Image.LANCZOS)
        img.save(save_path)

    print("=== Hoàn tất tạo spectrogram ===")
