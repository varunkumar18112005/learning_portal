---
slug: audio-processing
summary: Audio processing is the signal-processing foundation for speech, music and sound AI. Learn how sound is digitised (sampling rate, Nyquist and aliasing, bit depth, channels), loudness in decibels and normalisation, the Fourier transform and the short-time Fourier transform (window size versus time–frequency resolution), spectrograms, mel scales and MFCCs, filtering (low-pass, high-pass, band-pass) and resampling, pitch estimation, onset and tempo features, noise reduction by spectral subtraction, audio data augmentation (noise, time shift, speed and pitch change, SpecAugment), and audio classification pipelines and embeddings. These are implemented from scratch in NumPy, including aliasing, FFT, STFT trade-offs, a mel filterbank, filtering, pitch detection, spectral subtraction, and a sound-event classifier.
difficulty: intermediate
minutes: 50
prerequisites: [numpy, vectors-matrices]
visualizations: []
tags: [audio processing, sampling rate, nyquist, aliasing, fft, stft, spectrogram, mel spectrogram, mfcc, filtering, resampling, pitch detection, spectral subtraction, specaugment, librosa]
practice:
  - q: "Audio is recorded at 16 kHz. What is the highest frequency it can represent, and what happens to a 10 kHz tone?"
    solution: "The Nyquist frequency is half the sampling rate, 8 kHz. A 10 kHz tone above Nyquist aliases: it appears at |10 − 16| = 6 kHz, a false frequency. To avoid this, apply an anti-aliasing low-pass filter before sampling or downsampling."
  - q: "For an STFT at 16 kHz, compare a 512-sample window with a 64-sample window."
    solution: "512 samples = 32 ms, giving frequency resolution of 16000/512 = 31.25 Hz per bin (good for pitch and harmonics) but poor time resolution (smears fast transients). 64 samples = 4 ms, giving 250 Hz bins (poor frequency detail) but sharp timing (good for clicks and onsets). This is the time–frequency uncertainty trade-off; speech typically uses 25 ms windows with a 10 ms hop."
interview:
  - q: "Build a system that detects machine faults from microphone recordings in a factory."
    a: "Data: record normal and fault sounds across machines, load conditions and microphone positions, using a consistent sample rate (e.g. 16 kHz, higher if faults are ultrasonic-ish) and labelled events. Faults are rare, so also frame it as anomaly detection trained on normal sounds only. Pre-processing: resample, high-pass to remove hum and rumble below the frequencies of interest, normalise loudness, and split into 1 s windows with overlap. Features: log-mel spectrograms (or pretrained audio embeddings such as PANNs, BEATs or AST), plus domain features (spectral peaks at bearing frequencies, kurtosis). Models: a small CNN or embeddings with a classifier for known faults; an autoencoder or embedding-distance anomaly score for unknown faults, with thresholds set per machine type on validation data. Augmentation: mix in background factory noise at varying SNR, time shifts and gain changes. Evaluation: per-machine and per-microphone slices, AUC, and false alarms per day (an operational metric). Deployment: edge inference on a gateway, streaming windows, smoothing over several windows before alerting, and drift monitoring for new machines and microphones."
quiz:
  - kind: numeric
    prompt: "Nyquist frequency for audio sampled at 44,100 Hz (Hz)?"
    answer: 22050
    tolerance: 0
    explanation: "Half the sampling rate."
  - kind: mcq
    prompt: "The mel scale is used because:"
    options: ["It is linear in Hz", "It approximates human pitch perception — finer resolution at low frequencies", "It removes noise", "It doubles the sample rate"]
    answer: 1
    explanation: "Perceptually motivated."
  - kind: mcq
    prompt: "Increasing the STFT window length:"
    options: ["Improves time and frequency resolution", "Improves frequency resolution but worsens time resolution", "Improves time resolution only", "Has no effect"]
    answer: 1
    explanation: "Uncertainty trade-off."
---

## [overview] From sound waves to features

```text
air pressure → microphone → ADC (sample rate, bit depth) → waveform x[n]
   → framing + window → FFT → |X|² spectrogram → mel filterbank → log-mel → (DCT) → MFCC
   → model (CNN / transformer / embeddings) → prediction
```

| Concept | Key facts |
|---|---|
| Sampling rate | 8 kHz telephony, 16 kHz speech models, 44.1/48 kHz music; Nyquist = sr/2 |
| Bit depth | 16-bit ≈ 96 dB dynamic range; models use float32 in [−1, 1] |
| Decibels | dB = 20·log10(amplitude ratio) = 10·log10(power ratio) |
| STFT | window 20–50 ms, hop 10 ms, Hann window |
| Mel / log-mel | perceptual frequency scale; the standard input for audio models |
| MFCC | DCT of log-mel; compact, classic for speech |
| Augmentation | noise mixing at SNR, time shift, gain, speed/pitch, reverb, SpecAugment masks |

Libraries: **librosa**, **torchaudio**, soundfile, scipy.signal, pydub/ffmpeg.

## [why] Why this matters for AI engineers

- Every speech, music and sound model depends on correct audio handling; bugs (wrong sample rate, clipping, stereo mixing) silently ruin accuracy.
- Spectrogram-based features turn audio into "images" that CNNs and transformers can learn from.
- Domain tasks (machine monitoring, bio-acoustics, health sounds) need signal-processing intuition.

## [intuition] The intuition

A sound is a wiggle over time. The Fourier transform asks "which pure tones, mixed together, make this wiggle?" — like recovering the notes from a chord. A spectrogram does this for many short slices of time, giving a musical score: time on the x-axis, pitch on the y-axis, loudness as brightness. Short slices show *when* precisely; long slices show *which note* precisely — you can't have both at once.

## [technical] How it works

- **DFT**: $X[k] = \sum_n x[n] e^{-2\pi i kn/N}$; bin k ↔ frequency k·sr/N. FFT computes it in O(N log N).
- **Windowing**: tapering (Hann) reduces spectral leakage from frame edges.
- **Mel**: $m = 2595 \log_{10}(1 + f/700)$; triangular filters spaced evenly in mel.
- **Filtering**: FIR/IIR filters (scipy `butter`, `sosfiltfilt`); resampling with anti-aliasing (`resample_poly`).
- **Pitch**: autocorrelation peak lag → f0 = sr/lag (YIN/pYIN are robust variants).
- **Spectral subtraction**: estimate noise spectrum from silent frames, subtract magnitude, keep phase.
- **SpecAugment**: mask random time and frequency bands of the spectrogram during training.

```pysnippet
import librosa, numpy as np
y, sr = librosa.load("clip.wav", sr=16000, mono=True)              # resample + mixdown on load
S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160, n_mels=80)
logmel = librosa.power_to_db(S, ref=np.max)
mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=13)
f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
```

## [simple] A simple program to start with

Sound is a list of numbers that go up and down. Count how often they do it to find the pitch.

```python
import math

rate = 1000                       # numbers per second
pitch = 5                         # 5 waves per second
sound = [math.sin(2 * math.pi * pitch * i / rate + 0.1) for i in range(rate)]

waves = 0
for before, after in zip(sound, sound[1:]):
    if before < 0 and after >= 0:
        waves = waves + 1

print("Waves in one second:", waves)
```

```output
Waves in one second: 5
```

**What it does:** Each time the sound goes from below zero to above zero, a new wave starts. We made a sound with 5 waves per second, and we counted 5. More waves per second give a higher tone.

## [example] Worked example: bins and dB

16 kHz audio, n_fft = 400 (25 ms): bin spacing = 16000/400 = **40 Hz**; 201 frequency bins (0 to 8 kHz). Halving an amplitude changes level by 20·log10(0.5) ≈ **−6 dB**.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
SR = 16000
t = np.arange(SR) / SR

# 1) Aliasing: a 10 kHz tone sampled at 16 kHz appears at 6 kHz
x = np.sin(2 * np.pi * 10000 * t)
spec = np.abs(np.fft.rfft(x))
freqs = np.fft.rfftfreq(len(x), 1 / SR)
print(f"10 kHz tone at 16 kHz sampling -> FFT peak at {freqs[spec.argmax()]:.0f} Hz (alias); Nyquist = {SR // 2} Hz")

# 2) FFT of a chord: recover the notes
chord = sum(np.sin(2 * np.pi * f * t) * a for f, a in [(220, 1.0), (277.2, 0.7), (329.6, 0.5)])
spec = np.abs(np.fft.rfft(chord * np.hanning(len(chord))))
is_peak = (spec[1:-1] > spec[:-2]) & (spec[1:-1] > spec[2:])                 # local maxima, not neighbouring bins
cands = np.where(is_peak)[0] + 1
peaks = cands[np.argsort(spec[cands])[-3:]]
print("chord notes found:", sorted(np.round(freqs[peaks], 1).tolist()), "Hz (A3, C#4, E4)")

# 3) STFT time-frequency trade-off: a 1 kHz tone plus a click at 0.5 s
sig = np.sin(2 * np.pi * 1000 * t)
sig[8000] += 20
def stft(x, n_fft, hop):
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
    return np.abs(np.fft.rfft(frames, axis=1))
for n_fft in (64, 512, 2048):
    S = stft(sig, n_fft, n_fft // 4)
    click_frames = int(np.sum(S[:, -S.shape[1] // 4:].mean(1) > 5 * np.median(S[:, -S.shape[1] // 4:].mean(1))))
    print(f"n_fft {n_fft:4d}: bin width {SR / n_fft:6.1f} Hz, window {n_fft / SR * 1000:5.1f} ms, click spread over "
          f"{click_frames * (n_fft // 4) / SR * 1000:6.1f} ms of frames")

# 4) Decibels and peak normalisation
quiet = 0.05 * chord / np.abs(chord).max()
print(f"\nquiet clip peak {20 * np.log10(np.abs(quiet).max()):.1f} dBFS -> normalised to -1 dBFS (gain x{10 ** (-1 / 20) / np.abs(quiet).max():.1f})")

# 5) Pitch detection by autocorrelation
def pitch(x, fmin=60, fmax=500):
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    lo, hi = SR // fmax, SR // fmin
    lag = lo + np.argmax(ac[lo:hi])
    return SR / lag
voice = sum(np.sin(2 * np.pi * 140 * h * t[:2048]) / h for h in range(1, 6)) + 0.3 * rng.normal(size=2048)
print(f"estimated pitch of a 140 Hz harmonic 'voice' in noise: {pitch(voice):.1f} Hz")

# 6) Spectral subtraction denoising
clean = np.sin(2 * np.pi * 440 * t) * (t > 0.3) * (t < 0.8)
noisy = clean + 0.4 * rng.normal(size=SR)
n_fft, hop = 512, 128
frames = np.lib.stride_tricks.sliding_window_view(noisy, n_fft)[::hop] * np.hanning(n_fft)
X = np.fft.rfft(frames, axis=1)
noise_mag = np.abs(X[:30]).mean(0)                      # first 0.25 s is noise only
mag = np.maximum(np.abs(X) - 2.0 * noise_mag, 0.05 * np.abs(X))
Y = mag * np.exp(1j * np.angle(X))
out = np.zeros(len(noisy))
win = np.zeros(len(noisy))
for i, fr in enumerate(np.fft.irfft(Y, axis=1)):
    out[i * hop:i * hop + n_fft] += fr * np.hanning(n_fft)
    win[i * hop:i * hop + n_fft] += np.hanning(n_fft) ** 2
ok = win > 0.5                                                                   # ignore the clip edges with no full overlap
out[ok] /= win[ok]
snr = lambda ref, est: 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - est) ** 2))
print(f"spectral subtraction (over-subtraction 2.0): SNR {snr(clean[ok], noisy[ok]):.1f} dB -> {snr(clean[ok], out[ok]):.1f} dB")

print("(a steady tone is the easy case; on speech, spectral subtraction leaves 'musical noise' - neural denoisers do better)")

# 7) Sound-event classifier on log-mel features with noise augmentation
def mel_fb(n_fft=512, n_mels=32):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    bins = np.floor((n_fft + 1) * imel(np.linspace(0, mel(SR / 2), n_mels + 2)) / SR).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return fb
FB = mel_fb()
def make(kind, snr_db):
    tt = t[:8000]
    f0 = rng.uniform(0.9, 1.1)
    if kind == "alarm":
        s = np.sign(np.sin(2 * np.pi * 900 * f0 * tt)) * (np.sin(2 * np.pi * 4 * tt) > 0)
    elif kind == "engine":
        s = sum(np.sin(2 * np.pi * 60 * f0 * h * tt) / h for h in range(1, 8))
    elif kind == "knock":
        s = np.zeros(8000)
        [s.__setitem__(slice(p, p + 200), rng.normal(size=200) * np.exp(-np.arange(200) / 30)) for p in rng.integers(0, 7800, 4)]
    else:
        s = np.sin(2 * np.pi * (300 + 2000 * tt) * f0 * tt)                              # chirp / bird
    n = rng.normal(size=8000)
    n *= np.sqrt(np.mean(s ** 2) / 10 ** (snr_db / 10)) / n.std()
    return s + n
def logmel_feats(x):
    P = stft(x, 512, 160) ** 2
    L = np.log(P @ FB.T + 1e-8)
    return np.r_[L.mean(0), L.std(0)]
kinds = ["alarm", "engine", "knock", "chirp"]
def dataset(n, snrs):
    return (np.array([logmel_feats(make(k, rng.choice(snrs))) for k in kinds for _ in range(n)]), np.repeat(range(4), n))
Xc, yc = dataset(80, [20])
Xa, ya = dataset(80, [20, 5, 0])
Xtest, ytest = dataset(40, [0])
for name, (Xt, yt_) in {"clean training (20 dB)": (Xc, yc), "noise-augmented training": (Xa, ya)}.items():
    m = LogisticRegression(max_iter=3000).fit(Xt, yt_)
    print(f"{name:26s} -> accuracy on 0 dB test: {m.score(Xtest, ytest):.3f}")
print(f"worked example: bin width {16000 / 400:.0f} Hz, halving amplitude = {20 * np.log10(0.5):.1f} dB")
```

## [mistakes] Common mistakes

- **Mismatched sample rates** between training and inference (or forgetting to resample).
- **Downsampling without anti-aliasing**; clipping when normalising or mixing.
- **Stereo/mono confusion**; ignoring channel and microphone differences.
- **No noise/reverb augmentation** — models fail in real environments.
- **Using linear-magnitude spectrograms** instead of log/dB scaling for models.
- **Leaking recordings** from the same session/speaker across train and test.

## [summary] Key takeaways

- Sampling rate sets the representable band (Nyquist); bit depth sets dynamic range; dB measures level.
- FFT/STFT reveal frequency content; window size trades time vs frequency resolution.
- Log-mel spectrograms and MFCCs are the standard features; pitch, onsets and filters add domain signal.
- Augment with noise, shifts and SpecAugment, and keep audio handling consistent end to end.
