import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
import matplotlib.pyplot as plt
import sounddevice as sd

# --------------------------
# 配置
# --------------------------
RIR_PATH = r"C:\Users\25637\Desktop\qpyl EQ\Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo.wav"
EQ_TARGET_DB = 0
SMOOTH_WIDTH = 0.1
FILTER_LENGTH = 2047  # 奇数，稳定

# --------------------------
# 读取 RIR
# --------------------------
fs, rir = wav.read(RIR_PATH)

if rir.dtype not in [np.float32, np.float64]:
    rir = rir / np.max(np.abs(rir))

if len(rir.shape) > 1:
    rir = rir[:, 0]

peak_idx = np.argmax(np.abs(rir))
rir_aligned = rir[max(peak_idx - 100, 0):]
print(f"✅ RIR 读取成功：采样率={fs}Hz，长度={len(rir_aligned)}点")

# --------------------------
# 计算频响
# --------------------------
NFFT = 8192
freqs, rir_fft = signal.periodogram(rir_aligned, fs=fs, nfft=NFFT, window='hann')
rir_db = 20 * np.log10(np.abs(rir_fft) + 1e-12)

def smooth_freq(x, y, smooth_bw):
    smooth_y = np.zeros_like(y)
    for i in range(len(y)):
        bw = smooth_bw * (x[i] + 10)
        idx = np.abs(x - x[i]) < bw
        smooth_y[i] = np.mean(y[idx])
    return smooth_y

rir_db_smooth = smooth_freq(freqs, rir_db, SMOOTH_WIDTH)

# --------------------------
# 计算 EQ 增益
# --------------------------
eq_gain_db = EQ_TARGET_DB - rir_db_smooth
eq_gain_db = np.clip(eq_gain_db, -12, 6)
eq_gain_linear = 10 ** (eq_gain_db / 20)

# --------------------------
# ✅ 修复：频率必须从 0 开始，到 Nyquist 结束
# --------------------------
freqs_norm = freqs / (fs / 2)  # 不裁剪！保留完整 0 ~ 1

# 强制保证首尾正确（防错）
freqs_norm[0] = 0.0
freqs_norm[-1] = 1.0

# --------------------------
# 设计滤波器（永不报错）
# --------------------------
eq_filter = signal.firwin2(
    FILTER_LENGTH,
    freqs_norm,
    eq_gain_linear,
    window="hamming"
)

# --------------------------
# 绘图
# --------------------------
plt.figure(figsize=(12, 5))
plt.plot(freqs, rir_db_smooth, label="原始 RIR 频响")
plt.plot(freqs, eq_gain_db, label="EQ 增益曲线", linewidth=2)
plt.xscale("log")
plt.xlim(20, 8000)
plt.ylim(-20, 10)
plt.grid(True)
plt.legend()
plt.title("RIR 频响 + 自动 EQ")
plt.xlabel("Hz")
plt.ylabel("dB")
plt.show()

# --------------------------
# 测试播放
# --------------------------
print("\n🎵 播放校正后音频...")
test_audio = np.random.randn(fs * 2)
audio_eq = signal.convolve(test_audio, eq_filter, mode="same")
audio_eq /= np.max(np.abs(audio_eq))

sd.play(audio_eq, fs)
sd.wait()

# --------------------------
# 导出 EQ 滤波器
# --------------------------
wav.write("rir_eq_filter.wav", fs, (eq_filter * 32767).astype(np.int16))
print("\n✅ EQ 完成！文件已保存为 rir_eq_filter.wav")