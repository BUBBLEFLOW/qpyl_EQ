# RIR Auto EQ Project

这个项目用于根据房间脉冲响应 RIR(Room Impulse Response) 自动设计 EQ/FIR 滤波器，并输出校正后的 RIR。

当前目录里的主要文件：

- `EQ.py`: 第一版实验脚本，读取 RIR、计算频响、生成 FIR EQ，并播放测试噪声。
- `EQ2.py`: 改进版脚本，读取 RIR、设计最小相位 FIR EQ，并输出校正后的 RIR。
- `Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo.wav`: 原始 RIR。
- `Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo_eq_corrected.wav`: EQ 校正后的 RIR。
- `rir_eq_filter.wav`: `EQ.py` 输出的 FIR EQ 滤波器。
- `eq_before_after_spectrum.png`: 原始 RIR 和 EQ 后 RIR 的频谱对比图。

## 1. 麦克风内存限制: 48 kHz 下只支持 1.2 s

如果麦克风端只能缓存 48 kHz 采样率下 1.2 s 的音频，那么最大采样点数为：

```text
48000 * 1.2 = 57600 samples
```

对应内存占用取决于采样格式：

```text
16-bit mono PCM: 57600 * 2 bytes = 115200 bytes = 112.5 KiB
24-bit mono PCM: 57600 * 3 bytes = 172800 bytes = 168.75 KiB
32-bit float mono: 57600 * 4 bytes = 230400 bytes = 225 KiB
```

因此，在麦克风端部署时，RIR 或录音缓存长度必须限制在 57600 个采样点以内。如果原始 RIR 超过 1.2 s，需要截断或只保留主要能量段。

当前实验文件是 16 kHz、2.0 s、32000 samples。它在当前文件采样率下没有超过 32000 samples，但如果等效换算到 48 kHz、2.0 s，则是：

```text
48000 * 2.0 = 96000 samples
```

这会超过麦克风 1.2 s 的缓存限制。因此面向麦克风平台时，建议使用：

```text
48 kHz, <= 1.2 s, <= 57600 samples
```

## 2. LSM 之间延迟小于 10 ms

如果 LSM 之间的相对延迟需要小于 10 ms，在 48 kHz 下对应的最大样本偏移为：

```text
48000 * 0.010 = 480 samples
```

也就是说，不同 LSM 通道之间的对齐误差应控制在 480 samples 以内。

如果延迟超过 10 ms，会带来两个问题：

- 多通道合成时，相位关系会变差，可能出现梳状滤波。
- 用 RIR 估计 EQ 时，峰值位置不稳定会影响时域对齐，进一步影响相位和校正结果。

建议处理方式：

- 每个 LSM 通道单独找 RIR 峰值并对齐。
- 对齐后再做频响估计和 EQ 设计。
- 如果只做单通道幅度 EQ，固定延迟对幅度谱影响很小；如果做多通道、相位或空间校正，延迟必须严格补偿。

## 3. 手机延迟 1/60 s，麦克风是否有影响

手机延迟：

```text
1 / 60 s = 0.0166667 s = 16.67 ms
```

在 48 kHz 下对应：

```text
48000 / 60 = 800 samples
```

这个延迟大于第 2 点的 10 ms 阈值。

对 EQ 的影响分情况看：

- 如果手机延迟是固定延迟，只会把整段 RIR 在时间上整体后移。对幅度频响 EQ 基本没有影响，因为固定延迟主要改变相位，不改变幅度谱。
- 如果脚本会根据 RIR 最大峰值重新对齐，例如 `EQ.py` 中使用峰值位置裁剪 RIR，那么固定手机延迟通常可以被自动消除。
- 如果手机延迟不稳定，例如每次播放/录音链路的 buffer 延迟不同，那么会影响多次测量的一致性，也会影响 LSM 之间的同步。
- 麦克风本身的采集延迟如果是固定的，也主要表现为整体时间偏移，可以通过峰值对齐消除。
- 麦克风的频率响应会影响 EQ。因为测到的 RIR 实际上包含了扬声器、房间、手机播放链路和麦克风响应。如果没有麦克风校准文件，设计出来的 EQ 会同时补偿房间和麦克风自身的频响误差。

结论：

```text
固定手机延迟/固定麦克风延迟: 对幅度 EQ 影响小，可通过 RIR 峰值对齐处理。
不稳定延迟: 会影响测量一致性，需要同步或多次测量取稳定结果。
麦克风频响不平: 会影响 EQ 目标，最好使用校准麦克风或麦克风校准曲线。
```

## 4. 滤波器阶数、FFT 点数、主机算力和 EQ 前后谱图

### 当前脚本参数

`EQ.py` 中的参数：

```text
FILTER_LENGTH = 2047
NFFT = 8192
```

这里 `FILTER_LENGTH` 是 FIR 滤波器长度。严格说 FIR 阶数为：

```text
filter_order = FILTER_LENGTH - 1 = 2046
```

`EQ2.py` 中的默认参数：

```text
fir_len = 1025
f_low = 80 Hz
f_high = 12000 Hz
smooth_bins = 121
max_boost_db = 8 dB
max_cut_db = 8 dB
```

因此 `EQ2.py` 默认 FIR 阶数为：

```text
filter_order = 1025 - 1 = 1024
```

`EQ2.py` 的 FFT 点数由输入 RIR 长度自动决定：

```python
n_fft = next_pow_2(max(len(rir) * 8, 16384))
```

当前原始 RIR 长度是 32000 samples，所以：

```text
len(rir) * 8 = 256000
n_fft = next_pow_2(256000) = 262144
```

如果使用麦克风上限 48 kHz、1.2 s，即 57600 samples：

```text
len(rir) * 8 = 460800
n_fft = next_pow_2(460800) = 524288
```

### 推荐滤波器长度

面向主机离线计算：

```text
fir_len = 1025 或 2049
```

面向实时设备或移动端：

```text
fir_len = 257 / 513 / 1025
```

长度越大，低频分辨率和校正精度越好，但计算量和延迟越高。

在 48 kHz 下，FIR 长度对应的大致时间长度为：

```text
257 taps  -> 5.35 ms
513 taps  -> 10.69 ms
1025 taps -> 21.35 ms
2049 taps -> 42.69 ms
```

如果系统要求 LSM 之间延迟小于 10 ms，实时链路中不建议直接使用很长的线性相位 FIR。当前 `EQ2.py` 生成的是最小相位 FIR，感知延迟会比线性相位 FIR 更小，但实际部署仍需要测量端到端延迟。

### 主机算力

离线设计 EQ 时，主要计算量来自 FFT：

```text
O(n_fft * log2(n_fft))
```

当前实验文件对应 `n_fft = 262144`，普通 PC 可以很快完成。

实时应用 EQ 时，如果直接时域卷积，计算量约为：

```text
sample_rate * fir_len multiply-add per second
```

以 48 kHz 为例：

```text
fir_len = 1025 -> 48000 * 1025 = 49.2M multiply-add/s
fir_len = 2049 -> 48000 * 2049 = 98.4M multiply-add/s
```

如果主机或 DSP 算力有限，建议：

- 实时端使用 257/513/1025 taps。
- 离线或主机端可以使用 1025/2049 taps。
- 长滤波器实时运行时使用分块 FFT 卷积，而不是直接时域卷积。

### 输出 EQ 前后的谱图

`EQ.py` 已经会显示原始 RIR 频响和 EQ 增益曲线，但它没有直接保存 EQ 前后对比图。

可以在 `EQ2.py` 中生成校正后的 RIR 后，对原始 RIR 和校正后 RIR 分别计算频谱，并保存为图片。推荐输出文件名：

```text
eq_before_after_spectrum.png
```

当前目录中已经生成了该谱图：

![EQ before and after spectrum](eq_before_after_spectrum.png)

推荐绘图逻辑：

```python
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import uniform_filter1d

before, fs = sf.read("Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo.wav")
after, _ = sf.read("Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo_eq_corrected.wav")

before = np.asarray(before, dtype=np.float64).flatten()
after = np.asarray(after, dtype=np.float64).flatten()

n_fft = 262144
freqs = rfftfreq(n_fft, 1.0 / fs)

before_db = 20 * np.log10(np.abs(rfft(before, n=n_fft)) + 1e-12)
after_db = 20 * np.log10(np.abs(rfft(after, n=n_fft)) + 1e-12)

before_db = uniform_filter1d(before_db, size=121, mode="nearest")
after_db = uniform_filter1d(after_db, size=121, mode="nearest")

plt.figure(figsize=(12, 6))
plt.plot(freqs, before_db, label="Before EQ")
plt.plot(freqs, after_db, label="After EQ")
plt.xscale("log")
plt.xlim(20, fs / 2)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.title("RIR Spectrum Before / After EQ")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.savefig("eq_before_after_spectrum.png", dpi=160)
plt.show()
```

谱图判断标准：

- EQ 后曲线不一定完全水平，因为补偿量被限制在 `max_boost_db` 和 `max_cut_db` 内。
- 低于 `f_low = 80 Hz` 的部分默认不强行补偿。
- 高于 `f_high = 12000 Hz` 的部分默认不强行补偿。
- 如果 EQ 后曲线比 EQ 前更平滑、更接近目标曲线，说明校正方向正确。

## 运行

安装依赖：

```bash
pip install numpy scipy matplotlib sounddevice soundfile
```

运行第一版：

```bash
python EQ.py
```

运行改进版：

```bash
python EQ2.py
```

注意：脚本中的 wav 路径目前是绝对路径。如果移动项目目录，需要把 `RIR_PATH` 和 `OUT_PATH` 改成新的路径，或者改成相对路径。

## 5. 输入一段音乐，输出 EQ 校准前/后的语谱图

可以使用 GitHub 上的 CC0 WAV 示例作为 `test.wav`。这是一个短的 acoustic guitar sample，适合快速测试 EQ 前后区别。

文件页面：

```text
https://github.com/pdx-cs-sound/wavs
```

直接下载链接：

```text
https://raw.githubusercontent.com/pdx-cs-sound/wavs/main/gc.wav
```

在 PowerShell 中下载为 `test.wav`：

```powershell
curl.exe -L "https://raw.githubusercontent.com/pdx-cs-sound/wavs/main/gc.wav" -o "test.wav"
```

如果你更想用 `Invoke-WebRequest`，也可以：

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/pdx-cs-sound/wavs/main/gc.wav" -OutFile "test.wav"
```

然后运行对比。脚本会默认读取当前目录下的 `test.wav`，不会自动播放：

```bash
python compare_audio_eq.py
```

Current behavior:

```text
1. Read test.wav by default.
2. Save EQ corrected audio to test_eq.wav.
3. Save one before/after spectrogram figure to test_spectrogram_before_after.png.
4. Do not play audio unless --play is specified.
```

也可以手动指定其他音频：

```bash
python compare_audio_eq.py other_audio.wav
```

运行后会在当前目录输出：

```text
test_eq.wav
test_spectrogram_before_after.png
```

如果仍然想播放 A/B 对比，可以加 `--play`：

```bash
python compare_audio_eq.py --play
```

如果想指定输出文件名：

```bash
python compare_audio_eq.py --out test_after_eq.wav
```

如果想关闭 RMS 响度匹配，查看真实 EQ 增益变化：

```bash
python compare_audio_eq.py --no-rms-match
```

注意：当前 RIR 是 16 kHz，所以脚本会把输入音乐重采样到 16 kHz 后再画图和保存。如果后续使用 48 kHz RIR，可以指定新的 RIR：

```bash
python compare_audio_eq.py --rir your_48k_rir.wav
```

### 语谱图脚本

下面代码已经保存为 `compare_audio_eq.py`：

```python
def spectrogram_db(audio: np.ndarray, fs: int):
    mono = to_mono(audio)
    nperseg = min(1024, len(mono))
    noverlap = min(nperseg - 1, int(nperseg * 0.75))
    freqs, times, spec = signal.spectrogram(
        mono,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="spectrum",
        mode="magnitude",
    )
    return freqs, times, 20.0 * np.log10(spec + 1e-12)


def save_spectrogram_comparison(before, after, fs, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    before_freqs, before_times, before_db = spectrogram_db(before, fs)
    after_freqs, after_times, after_db = spectrogram_db(after, fs)
    combined = np.concatenate([before_db.ravel(), after_db.ravel()])
    vmin, vmax = np.percentile(combined, [5, 99])

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)
    mesh = axes[0].pcolormesh(
        before_times, before_freqs, before_db,
        shading="auto", vmin=vmin, vmax=vmax, cmap="magma"
    )
    axes[0].set_title("Before EQ")
    axes[0].set_ylabel("Frequency (Hz)")

    axes[1].pcolormesh(
        after_times, after_freqs, after_db,
        shading="auto", vmin=vmin, vmax=vmax, cmap="magma"
    )
    axes[1].set_title("After EQ")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")

    fig.colorbar(mesh, ax=axes, label="Magnitude (dB)")
    fig.suptitle("Spectrogram Before / After EQ")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
```
