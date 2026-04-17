import numpy as np
import soundfile as sf
from scipy import signal
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import uniform_filter1d


RIR_PATH = r"C:\Users\25637\Desktop\qpyl EQ\Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo.wav"
OUT_PATH = r"C:\Users\25637\Desktop\qpyl EQ\Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo_eq_corrected.wav"


def next_pow_2(n: int) -> int:
    return 1 if n <= 1 else 2 ** int(np.ceil(np.log2(n)))


def minimum_phase_fir_from_mag(mag: np.ndarray, fir_len: int) -> np.ndarray:
    """
    根据目标幅度谱构造最小相位 FIR
    mag: 单边幅度谱, shape = [n_fft//2 + 1]
    """
    mag = np.maximum(mag, 1e-8)
    n_half = len(mag)
    n_fft = (n_half - 1) * 2

    # 构造双边对称 log-magnitude
    full_mag = np.concatenate([mag, mag[-2:0:-1]])
    log_mag = np.log(full_mag)

    cep = np.fft.ifft(log_mag).real

    min_cep = np.zeros_like(cep)
    min_cep[0] = cep[0]
    min_cep[1:n_fft // 2] = 2.0 * cep[1:n_fft // 2]
    min_cep[n_fft // 2] = cep[n_fft // 2]

    min_spec = np.exp(np.fft.fft(min_cep))
    h = np.fft.ifft(min_spec).real

    fir = h[:fir_len]
    fir *= signal.windows.hann(fir_len)

    # 归一化，避免整体增益漂移太大
    s = np.sum(np.abs(fir))
    if s > 0:
        fir /= s

    return fir.astype(np.float64)


def design_eq_fir_from_rir(
    rir: np.ndarray,
    fs: int,
    fir_len: int = 1025,
    f_low: float = 80.0,
    f_high: float = 12000.0,
    smooth_bins: int = 121,
    max_boost_db: float = 8.0,
    max_cut_db: float = 8.0,
    tilt_db_per_oct: float = 0.0,
) -> np.ndarray:
    """
    从 RIR 自动设计 EQ 补偿 FIR
    tilt_db_per_oct = 0 表示目标为平直响应
    """
    rir = np.asarray(rir, dtype=np.float64).flatten()

    n_fft = next_pow_2(max(len(rir) * 8, 16384))
    spec = rfft(rir, n=n_fft)
    freqs = rfftfreq(n_fft, 1.0 / fs)

    mag = np.abs(spec)
    mag = np.maximum(mag, 1e-8)
    mag_db = 20.0 * np.log10(mag)

    # 平滑频响，避免对尖锐凹陷做过补偿
    smooth_bins = max(5, int(smooth_bins) | 1)  # 保证是奇数
    mag_db_smooth = uniform_filter1d(mag_db, size=smooth_bins, mode="nearest")

    valid = (freqs >= f_low) & (freqs <= min(f_high, fs / 2 - 1))
    if not np.any(valid):
        raise ValueError("有效频段为空，请检查 f_low / f_high 参数。")

    # 目标曲线：默认平直；也可以做轻微下倾 house curve
    f_ref = 1000.0
    target_db = np.zeros_like(freqs)
    nz = freqs > 0
    target_db[nz] = tilt_db_per_oct * np.log2(freqs[nz] / f_ref)

    # 用有效频带平均值对齐目标曲线
    offset = np.mean(mag_db_smooth[valid] - target_db[valid])
    target_db = target_db + offset

    # 补偿量
    eq_db = target_db - mag_db_smooth
    eq_db = np.clip(eq_db, -max_cut_db, max_boost_db)

    # 带外不做激进补偿
    eq_db[~valid] = 0.0

    # 两端做平滑过渡，减少边界振铃
    edge = 32
    if len(eq_db) > 2 * edge:
        eq_db[:edge] *= np.linspace(0, 1, edge)
        eq_db[-edge:] *= np.linspace(1, 0, edge)

    eq_mag = 10.0 ** (eq_db / 20.0)
    fir = minimum_phase_fir_from_mag(eq_mag, fir_len=fir_len)
    return fir


def apply_eq_to_rir(rir: np.ndarray, eq_fir: np.ndarray) -> np.ndarray:
    corrected = signal.fftconvolve(rir, eq_fir, mode="full")
    peak = np.max(np.abs(corrected))
    if peak > 0:
        corrected = 0.99 * corrected / peak
    return corrected.astype(np.float32)


def main():
    rir, fs = sf.read(RIR_PATH)
    rir = np.asarray(rir, dtype=np.float64)

    # 多通道转单通道
    if rir.ndim == 2:
        rir = np.mean(rir, axis=1)

    # 去直流
    rir = rir - np.mean(rir)

    eq_fir = design_eq_fir_from_rir(
        rir=rir,
        fs=fs,
        fir_len=1025,         # 可改 2049，更精细但更长
        f_low=80.0,           # 低于这个频率不强行补偿
        f_high=12000.0,       # 高频补偿上限
        smooth_bins=121,      # 越大越保守
        max_boost_db=8.0,     # 最大提升
        max_cut_db=8.0,       # 最大衰减
        tilt_db_per_oct=0.0,  # 0=平直目标；-1.0 可做轻微下倾
    )

    corrected_rir = apply_eq_to_rir(rir, eq_fir)

    sf.write(OUT_PATH, corrected_rir, fs)

    print(f"已保存校正后的 RIR 到: {OUT_PATH}")
    print(f"采样率: {fs}")
    print(f"原始长度: {len(rir)} 样本")
    print(f"校正后长度: {len(corrected_rir)} 样本")


if __name__ == "__main__":
    main()