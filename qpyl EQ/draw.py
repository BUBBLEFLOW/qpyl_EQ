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