---
slug: speech-ai
summary: Speech AI covers recognising speech (ASR), generating it (TTS), and building voice interfaces. Learn the speech pipeline from waveform to log-mel features, then acoustic models such as CTC-based (wav2vec 2.0), encoder–decoder (Whisper) and transducer (RNN-T for streaming) models, decoding with beam search and language models, and evaluation with word error rate. Also covered are voice activity detection, speaker diarisation and speaker verification, text-to-speech (a text front-end, an acoustic model and a neural vocoder; voice cloning ethics), speech translation, and real-time voice agents (streaming ASR, endpointing, barge-in, latency budgets). A keyword spotter on synthetic spoken-digit-like audio is built and evaluated, along with WER computation, energy-based voice activity detection, and a voice-agent latency budget.
difficulty: advanced
minutes: 50
prerequisites: [audio-processing, transformers]
visualizations: []
next: audio-processing
tags: [speech recognition, asr, whisper, wav2vec, ctc, rnn-t, word error rate, tts, vocoder, voice activity detection, diarization, speaker verification, voice agents, streaming]
practice:
  - q: "Reference 'turn on the kitchen lights', hypothesis 'turn the kitchen light on'. Compute the WER."
    solution: "Align: turn=turn, 'on' deleted, the=the, kitchen=kitchen, lights→light (substitution), 'on' inserted. Errors = 1 deletion + 1 substitution + 1 insertion = 3, over 5 reference words, so WER = 0.60. WER can exceed 1 when there are many insertions."
  - q: "Why do real-time voice assistants use streaming ASR models (RNN-T, chunked attention) rather than full-utterance encoder–decoders?"
    solution: "Full-attention encoder–decoders (e.g. Whisper) need the complete audio segment before decoding, which adds latency equal to the utterance length plus compute. Streaming models emit partial transcripts as audio arrives (RNN-T is naturally monotonic and frame-synchronous; chunked or causal attention limits look-ahead), so downstream NLU or LLMs can start early and endpointing can respond within a few hundred milliseconds. The trade-off is slightly lower accuracy than full-context models."
interview:
  - q: "Design a voice customer-service agent with a sub-1-second response time."
    a: "Pipeline: telephony or WebRTC audio, then VAD and streaming ASR (partial results), endpointing (silence plus semantic end-of-turn detection), then the LLM (streaming, a fast model, with tools for account lookups), then streaming TTS (start speaking on the first sentence), with barge-in so the user can interrupt and TTS stops immediately. Latency budget: endpointing 200–300 ms after the user stops, ASR finalisation 100 ms, LLM time to first token 300–400 ms, TTS first audio 150 ms, network about 100 ms, giving about 0.9–1.0 s. Optimisations: speculative LLM calls on stable partial transcripts, caching common replies, filler or acknowledgement audio, regional deployment, and speech-to-speech models where appropriate. Quality: domain vocabulary boosting (account names, product terms), WER on the call-centre domain, task success rate, and escalation to humans. Compliance: consent and recording disclosures, PII redaction in transcripts, and no voice cloning without consent."
quiz:
  - kind: mcq
    prompt: "CTC (connectionist temporal classification) allows training ASR without:"
    options: ["Audio", "Frame-level alignments between audio and characters", "Labels", "GPUs"]
    answer: 1
    explanation: "Blank token + collapsing repeats."
  - kind: mcq
    prompt: "Speaker diarisation answers:"
    options: ["What was said", "Who spoke when", "Which language", "How loud"]
    answer: 1
    explanation: "Segments by speaker."
  - kind: mcq
    prompt: "The neural vocoder in a TTS system:"
    options: ["Converts text to phonemes", "Converts spectrogram features into a waveform", "Detects speech", "Computes WER"]
    answer: 1
    explanation: "e.g. HiFi-GAN."
---

## [overview] Speech AI landscape

| Task | Input → output | Models / tools |
|---|---|---|
| **ASR** (speech-to-text) | audio → text | Whisper, wav2vec 2.0/HuBERT + CTC, Conformer RNN-T, cloud APIs |
| **TTS** (text-to-speech) | text → audio | Tacotron/FastSpeech + HiFi-GAN, VITS, neural codec LMs |
| VAD | audio → speech segments | energy, WebRTC VAD, Silero VAD |
| Diarisation | audio → who spoke when | pyannote, NeMo (embeddings + clustering) |
| Speaker verification | audio → same speaker? | x-vectors, ECAPA-TDNN embeddings |
| Keyword spotting | audio → wake word | small CNNs on device |
| Speech translation | audio → text/speech in another language | Whisper (translate), SeamlessM4T |
| Voice agents | conversation | streaming ASR + LLM + streaming TTS, or speech-to-speech models |

## [why] Why this matters for AI engineers

- Voice is a primary interface for assistants, call centres, cars, accessibility.
- Transcription unlocks audio data (meetings, calls, media) for search, analytics and RAG.
- Real-time voice systems are a demanding latency and reliability engineering problem.

## [intuition] The intuition

Speech recognition first turns sound into a picture of which frequencies are active over time (spectrogram), then reads that picture like handwriting: some letters are drawn longer (held sounds), some are silent gaps. CTC lets the model say "blank" or repeat a letter while the sound continues, and then collapses repeats — so you can train without marking exactly when each letter was said.

## [technical] How it works

- **Features**: 16 kHz audio → 25 ms windows / 10 ms hop → STFT → mel filterbank → log (80 log-mels).
- **CTC**: per-frame distribution over characters + blank; loss sums over all alignments; decoding collapses repeats and removes blanks; beam search + LM improves accuracy.
- **Encoder–decoder (Whisper)**: 30 s log-mel windows → transformer encoder → autoregressive text decoder with task tokens (language, transcribe/translate, timestamps).
- **RNN-T**: encoder + prediction network + joiner; streaming-friendly.
- **Self-supervised pre-training**: wav2vec 2.0 / HuBERT learn from unlabeled audio, fine-tuned with little labeled data.
- **TTS**: text normalisation ("Dr." → "doctor", numbers) → phonemes → acoustic model (mel) → vocoder (waveform); prosody and speaker control.
- **WER** = (S + D + I) / N via edit distance on words; also CER, latency (real-time factor), and per-accent/noise slices.

```pysnippet
from faster_whisper import WhisperModel
model = WhisperModel("small", device="cuda", compute_type="float16")
segments, info = model.transcribe("call.wav", vad_filter=True, beam_size=5, initial_prompt="Acme Router X200, firmware")
for s in segments:
    print(f"[{s.start:6.2f} -> {s.end:6.2f}] {s.text}")
# diarisation: pyannote.audio Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")(wav)
```

## [simple] A simple program to start with

Speech recognition writes one letter for each short moment of sound, then cleans up the repeats.

```python
heard = "hh_e_ll_l_oo"          # _ means silence

text = ""
previous = ""
for letter in heard:
    if letter != previous and letter != "_":
        text = text + letter
    previous = letter

print(text)
```

```output
hello
```

**What it does:** A long "hh" becomes one h. The silence between the two l's tells us that there are really two of them. The result is "hello".

## [example] Worked example: CTC collapse

Frame outputs: `h h _ e e _ l l _ l o o` → collapse repeats: `h _ e _ l _ l o` → remove blanks: **hello**. The blank between the two l's is what allows a double letter.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
SR = 8000

# Synthetic 'spoken words': each word = a sequence of 3 formant-like tones with speaker/pitch/tempo variation + noise
WORDS = {"yes": [(300, 2300), (500, 1800), (700, 1200)], "no": [(400, 900), (500, 1000), (450, 800)],
         "stop": [(350, 2600), (600, 1300), (300, 700)], "go": [(450, 1100), (500, 800), (400, 700)]}
def say(word, snr_db=10):
    pitch = rng.uniform(0.8, 1.25)
    tempo = rng.uniform(0.8, 1.2)
    parts = []
    for f1, f2 in WORDS[word]:
        n = int(SR * 0.12 * tempo)
        t = np.arange(n) / SR
        seg = np.sin(2 * np.pi * f1 * pitch * t) + 0.6 * np.sin(2 * np.pi * f2 * pitch * t)
        parts.append(seg * np.hanning(n))
    sig = np.concatenate([np.zeros(int(SR * rng.uniform(0.05, 0.2)))] + parts + [np.zeros(int(SR * 0.1))])
    noise = rng.normal(0, 1, len(sig))
    noise *= np.sqrt(np.mean(sig ** 2) / 10 ** (snr_db / 10)) / noise.std()
    return sig + noise

def log_mel(sig, n_fft=256, hop=80, n_mels=24):
    frames = np.lib.stride_tricks.sliding_window_view(sig, n_fft)[::hop] * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(0, mel(SR / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / SR).astype(int)
    fb = np.zeros((n_mels, power.shape[1]))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return np.log(power @ fb.T + 1e-6)

def vad(sig, frame=160, k=2.0):                                     # energy-based voice activity detection
    e = np.array([np.mean(sig[i:i + frame] ** 2) for i in range(0, len(sig) - frame, frame)])
    active = e > k * np.percentile(e, 20)
    idx = np.where(active)[0]
    return (idx[0] * frame, (idx[-1] + 1) * frame) if len(idx) else (0, len(sig))

def features(sig):                                                  # VAD-trim -> log-mel -> pool over 3 time segments
    s, e = vad(sig)
    if e - s < int(0.2 * SR):
        s, e = 0, len(sig)                   # VAD unreliable in heavy noise: fall back to whole clip
    M = log_mel(sig[s:e])
    M = M - M.mean(0)                                               # cepstral-mean-style normalisation
    return np.concatenate([seg.mean(0) for seg in np.array_split(M, 3)])

labels = list(WORDS)
data = [(features(say(w)), i) for i, w in enumerate(labels) for _ in range(150)]
X = np.array([d[0] for d in data])
y = np.array([d[1] for d in data])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
print(f"keyword spotter accuracy at 10 dB SNR: {clf.score(Xte, yte):.3f}  (synthetic tones standing in for words)")
for snr in (5, 0, -5):
    Xn = np.array([features(say(w, snr)) for w in labels for _ in range(60)])
    yn = np.repeat(range(4), 60)
    print(f"  tested at {snr:3d} dB SNR (trained at 10 dB): {clf.score(Xn, yn):.3f}")

print("accuracy collapses in noise the model never saw: train with noise augmentation at many SNRs")
sig = say("stop")
s, e = vad(sig)
print(f"\nVAD: speech from {s / SR:.2f}s to {e / SR:.2f}s of a {len(sig) / SR:.2f}s clip")

def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    D = np.zeros((len(r) + 1, len(h) + 1), int)
    D[:, 0] = range(len(r) + 1)
    D[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return D[-1, -1] / len(r)
print(f"WER('turn on the kitchen lights' vs 'turn the kitchen light on') = {wer('turn on the kitchen lights', 'turn the kitchen light on'):.2f}")

def ctc_collapse(frames, blank="_"):
    out, prev = [], None
    for f in frames:
        if f != prev and f != blank:
            out.append(f)
        prev = f
    return "".join(out)
print("CTC collapse:", ctc_collapse(list("hh_ee_ll_loo")))

budget = {"endpointing": 250, "ASR finalise": 100, "LLM first token": 350, "TTS first audio": 150, "network": 100}
print(f"voice agent response latency budget: {sum(budget.values())} ms -> {budget}")
```

## [mistakes] Common mistakes

- **Evaluating WER without text normalisation** (casing, punctuation, numbers) — inflated or inconsistent numbers.
- **Testing only on clean audio** — accents, noise, far-field and telephony (8 kHz) degrade accuracy.
- **Ignoring hallucinations** in encoder–decoder ASR on silence/music (use VAD).
- **Poor endpointing** — cutting users off or waiting too long.
- **Missing domain vocabulary** (product names) — use prompts/boosting or fine-tuning.
- **Voice cloning without consent**; no disclosure that callers are talking to AI.

## [summary] Key takeaways

- Speech pipelines: waveform → log-mel → acoustic model (CTC / encoder–decoder / RNN-T) → decoding → text.
- Measure WER/CER after normalisation, across accents, noise and channels.
- VAD, diarisation and speaker embeddings complement ASR; TTS = front-end + acoustic model + vocoder.
- Real-time voice agents need streaming components, good endpointing, barge-in and a tight latency budget.
