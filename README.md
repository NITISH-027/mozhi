# Mozhi

**Speak a Hindi lecture. Understand it in your own language.**

Mozhi is a voice-first tutor for Indian classrooms. A student records (or uploads) a Hindi
lecture, picks Tamil, Malayalam, Telugu or Kannada, and Mozhi reads back a simple,
tutor-style explanation out loud in that language. The student can then **speak a doubt**
("explain again", "give an example") and get a spoken answer, hands-free.

Built for Scaler x Wispr Flow - Build for Bharat, Round 2 (theme: inclusive education).
The brief: *the main task is done by speaking.* In Mozhi, nothing in the core flow needs
typing, tapping through forms, or reading Hindi.

## Why

Millions of Indian students sit in Hindi-medium (or English-medium) classrooms while
thinking in Tamil, Malayalam, Telugu or Kannada. Recorded lectures and NCERT audio exist
in Hindi; the understanding gap is real. Mozhi turns the lecture they already have into
an explanation in the language they actually think in - and lets them ask back by voice.

## What it does

- **Record or upload** a Hindi lecture clip (browser microphone, mp3 / m4a / wav / webm).
- **Transcribes** the Hindi audio (speech-to-text tuned for classroom Hindi: technical
  vocabulary prompt, repetition cleanup, glossary post-correction).
- **Explains like a tutor** in the chosen language - simple sentences, keeps formulas and
  terms like (Wheatstone bridge), P/Q = R/S intact.
- **Speaks it aloud** with natural neural voices, and shows the text on screen.
- **Voice doubts**: tap, ask in your language or Hindi, get a spoken + written answer.
- **Honest badges**: every card names the engine that actually produced it
  (`REAL - WHISPER SMALL LOCAL`, `FALLBACK TRANSLATOR USED`, `CACHED - ...`). Nothing is mocked.

## Engine chain (works with ZERO secret keys)

| Step | Default (no keys) | Optional upgrade (free keys) |
| --- | --- | --- |
| Hindi ASR | Whisper `small`, offline on the server (`faster-whisper`, int8) | `GOOGLE_API_KEY` -> Gemini 3.5 Transcribe, or `GROQ_API_KEY` -> whisper-large-v3 |
| Tutor explanation / doubt answers | LLM via pollinations.ai (free, no key; text sent to third party) with Google/MyMemory Translate as fallback for the explanation step | `GOOGLE_API_KEY` -> Gemini 3.5 Flash |
| Doubt ASR | Whisper `small` local, auto language detect | same |
| Voice out | Microsoft edge-tts (free, no key): ta-IN-Pallavi, ml-IN-Sobhana, te-IN-Shruti, kn-IN-Sapna | same |

The repo contains **no keys**. `.env.example` documents the two optional ones. Keys only
improve quality; the app runs and demos without them. Optional-key paths are tried first
when present and every fallback is labeled on screen.

## Run it

```bash
pip install -r requirements.txt   # python 3.10+
sudo apt install ffmpeg           # if missing
uvicorn backend:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

Docker:

```bash
docker build -t mozhi . && docker run -p 8000:8000 mozhi
```

First run downloads the Whisper `small` model (~460 MB) once. A bundled 63 s sample
lecture (Wheatstone bridge, real classroom audio) is one tap away via **SAMPLE LECTURE**;
repeat runs of the same clip are served from a local cache instantly (engines ran for
real the first time - the UI says `CACHED`).

## 3-minute demo script

1. Tap the mic in the pill, speak/play 30 s of a Hindi lecture, tap stop -> transcript,
   Tamil explanation, spoken audio, all automatic.
2. Tap **EXPLAIN IN MALAYALAM** -> same lecture, Malayalam voice.
3. Tap **SPEAK YOUR DOUBT**, ask "yeh formula kahan use hota hai?" -> spoken + written
   answer in the chosen language.
4. Point at the engine badges: everything names its real engine.

## Honest limitations

- Whisper `small` is noticeably better at Hindi than at Tamil/Malayalam/Telugu/Kannada.
  Doubts spoken in Hindi or English are the reliable path; Indic-language doubt ASR works
  but can mis-hear. (With `GOOGLE_API_KEY`, ASR quality jumps.)
- The no-key LLM tier (pollinations.ai) is quota-limited; on quota, the explanation step
  falls back to direct translation and says so on the card (`FALLBACK TRANSLATOR USED`),
  and doubt-answering reports itself unavailable instead of faking.
- edge-tts needs network. Everything else can run fully offline.
- One pipeline runs at a time (deliberate: keeps small free-tier hosts from OOM-ing).

## Repo layout

```
backend.py        FastAPI app: /api/explain, /api/doubt, engine chains, cache, validation
asr_pipeline.py   Hindi ASR: VAD chunking, anti-repetition decode, glossary post-correction
static/index.html Grok-inspired single-page UI (self-hosted Geist font, no CDN)
static/art/       Generated hero + per-language line art
static/demo/      Bundled real sample lecture
static/cache/     Pre-warmed results for the sample clip (all 4 languages)
TEST_NOTES.md     Accuracy measurements (FLEURS WER, real-clip tests) and engine notes
.env.example      Optional keys - copy to .env locally; .env is git-ignored
```

## What it depends on

Python 3.10+, ffmpeg, faster-whisper, FastAPI, edge-tts, deep-translator, a browser with
MediaRecorder (any modern Chrome/Edge/Firefox). Optional: Google AI Studio key.

Launch plan: deploy on a free Render/Fly instance (Dockerfile included), share the link
with 5 government-school teachers in TN/Kerala for feedback, iterate on doubt quality.
