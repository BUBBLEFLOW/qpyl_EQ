from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from EQ2 import design_eq_fir_from_rir


DEFAULT_RIR_PATH = Path(__file__).with_name(
    "Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo.wav"
)
DEFAULT_AUDIO_PATH = Path(__file__).with_name("test.wav")


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, fs = sf.read(path, always_2d=True)
    return np.asarray(audio, dtype=np.float64), int(fs)


def to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    return np.mean(audio, axis=1)


def resample_audio(audio: np.ndarray, src_fs: int, dst_fs: int) -> np.ndarray:
    if src_fs == dst_fs:
        return audio

    gcd = np.gcd(src_fs, dst_fs)
    up = dst_fs // gcd
    down = src_fs // gcd
    return signal.resample_poly(audio, up, down, axis=0)


def apply_fir(audio: np.ndarray, fir: np.ndarray) -> np.ndarray:
    channels = []
    for ch in range(audio.shape[1]):
        channels.append(signal.fftconvolve(audio[:, ch], fir, mode="same"))
    return np.stack(channels, axis=1)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def match_rms(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    target_rms = rms(target)
    if target_rms <= 1e-9:
        return target
    return target * (rms(reference) / target_rms)


def limit_peak(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    max_abs = float(np.max(np.abs(audio)))
    if max_abs > peak:
        audio = audio * (peak / max_abs)
    return audio


def spectrogram_db(audio: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mono = to_mono(audio)
    if len(mono) < 2:
        raise ValueError("Audio is too short to plot a spectrogram.")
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
    spec_db = 20.0 * np.log10(spec + 1e-12)
    return freqs, times, spec_db


def save_spectrogram_comparison(
    before: np.ndarray,
    after: np.ndarray,
    fs: int,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    before_freqs, before_times, before_db = spectrogram_db(before, fs)
    after_freqs, after_times, after_db = spectrogram_db(after, fs)

    combined = np.concatenate([before_db.ravel(), after_db.ravel()])
    vmin, vmax = np.percentile(combined, [5, 99])

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)

    before_mesh = axes[0].pcolormesh(
        before_times,
        before_freqs,
        before_db,
        shading="auto",
        vmin=vmin,
        vmax=vmax,
        cmap="magma",
    )
    axes[0].set_title("Before EQ")
    axes[0].set_ylabel("Frequency (Hz)")

    axes[1].pcolormesh(
        after_times,
        after_freqs,
        after_db,
        shading="auto",
        vmin=vmin,
        vmax=vmax,
        cmap="magma",
    )
    axes[1].set_title("After EQ")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")

    for ax in axes:
        ax.set_ylim(0, fs / 2)

    fig.colorbar(before_mesh, ax=axes, label="Magnitude (dB)")
    fig.suptitle("Spectrogram Before / After EQ")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def play_ab(before: np.ndarray, after: np.ndarray, fs: int) -> None:
    import sounddevice as sd

    print("\nPlaying original audio...")
    sd.play(before, fs)
    sd.wait()

    time.sleep(0.8)

    print("Playing EQ corrected audio...")
    sd.play(after, fs)
    sd.wait()


def build_eq_filter(
    rir_path: Path,
    fir_len: int,
    f_low: float,
    f_high: float,
    smooth_bins: int,
    max_boost_db: float,
    max_cut_db: float,
) -> tuple[np.ndarray, int]:
    rir, rir_fs = read_audio(rir_path)
    rir_mono = to_mono(rir)
    rir_mono = rir_mono - np.mean(rir_mono)

    eq_fir = design_eq_fir_from_rir(
        rir=rir_mono,
        fs=rir_fs,
        fir_len=fir_len,
        f_low=f_low,
        f_high=f_high,
        smooth_bins=smooth_bins,
        max_boost_db=max_boost_db,
        max_cut_db=max_cut_db,
        tilt_db_per_oct=0.0,
    )
    return eq_fir, rir_fs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply RIR-based EQ and save before/after spectrograms."
    )
    parser.add_argument(
        "audio",
        type=Path,
        nargs="?",
        default=DEFAULT_AUDIO_PATH,
        help="Input wav/flac/audio file to compare. Default: test.wav",
    )
    parser.add_argument(
        "--rir",
        type=Path,
        default=DEFAULT_RIR_PATH,
        help="RIR wav used to design the EQ filter.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for EQ corrected audio. Default: <input>_eq.wav",
    )
    parser.add_argument(
        "--spectrogram-out",
        type=Path,
        default=None,
        help=(
            "Output path for the before/after spectrogram image. "
            "Default: <input>_spectrogram_before_after.png"
        ),
    )
    parser.add_argument("--fir-len", type=int, default=1025)
    parser.add_argument("--f-low", type=float, default=80.0)
    parser.add_argument("--f-high", type=float, default=12000.0)
    parser.add_argument("--smooth-bins", type=int, default=121)
    parser.add_argument("--max-boost-db", type=float, default=8.0)
    parser.add_argument("--max-cut-db", type=float, default=8.0)
    parser.add_argument(
        "--no-rms-match",
        action="store_true",
        help="Do not loudness-match EQ output to the original before plotting/saving.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Also play original audio and EQ corrected audio after saving files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    audio_path = args.audio
    rir_path = args.rir
    out_path = args.out
    if out_path is None:
        out_path = audio_path.with_name(f"{audio_path.stem}_eq.wav")
    spectrogram_path = args.spectrogram_out
    if spectrogram_path is None:
        spectrogram_path = audio_path.with_name(
            f"{audio_path.stem}_spectrogram_before_after.png"
        )

    if not audio_path.exists():
        raise FileNotFoundError(f"Input audio not found: {audio_path}")
    if not rir_path.exists():
        raise FileNotFoundError(f"RIR not found: {rir_path}")

    print(f"Input audio: {audio_path}")
    print(f"RIR: {rir_path}")

    eq_fir, eq_fs = build_eq_filter(
        rir_path=rir_path,
        fir_len=args.fir_len,
        f_low=args.f_low,
        f_high=args.f_high,
        smooth_bins=args.smooth_bins,
        max_boost_db=args.max_boost_db,
        max_cut_db=args.max_cut_db,
    )

    audio, audio_fs = read_audio(audio_path)
    if audio_fs != eq_fs:
        print(f"Resampling input audio from {audio_fs} Hz to {eq_fs} Hz.")
        audio = resample_audio(audio, audio_fs, eq_fs)

    before = limit_peak(audio)
    after = apply_fir(before, eq_fir)

    if not args.no_rms_match:
        after = match_rms(before, after)

    after = limit_peak(after)

    sf.write(out_path, after, eq_fs)
    save_spectrogram_comparison(before, after, eq_fs, spectrogram_path)

    print(f"EQ FIR length: {len(eq_fir)} taps")
    print(f"EQ FIR order: {len(eq_fir) - 1}")
    print(f"Sample rate: {eq_fs} Hz")
    print(f"Saved EQ corrected audio: {out_path}")
    print(f"Saved before/after spectrogram: {spectrogram_path}")

    if args.play:
        play_ab(before, after, eq_fs)


if __name__ == "__main__":
    main()
