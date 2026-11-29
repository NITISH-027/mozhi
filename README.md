# 🎙️ Mozhi - the voice-first AI tutor for Bharat

> 🎬 **Demo video (YouTube):** https://youtu.be/PASTE_VIDEO_ID_HERE
>
> _(upload the demo to YouTube - public or unlisted, 3 min max - and paste the link above)_
>
> 🌐 **Live app:** https://mozhi-lp9x.onrender.com

## 🧩 Project Overview & Problem Solved

A classroom lecture in Hindi leaves out crores of South Indian students who think in Tamil, Malayalam, Telugu or Kannada. Mozhi closes that gap: a student uploads or records a Hindi lecture clip, and Mozhi explains the lesson like a patient tutor, spoken aloud in their own language. They can then ask a doubt by voice, in their language or Hindi, and hear the answer. Built for the Scaler x Wispr "Build for Bharat" hackathon (Round 2, inclusive education): the main task is done entirely by speaking.

## ✨ Key Features

- 🎧 Upload or record a Hindi lecture clip (mp3 / m4a / wav, mic built in)
- 🗣️ Tutor-style explanation spoken in Tamil, Malayalam, Telugu or Kannada, with on-screen text
- ❓ Voice doubts: tap, ask, tap, listen
- 🏷️ Honest engine badges: every card names the engine that actually produced it (REAL / CACHED / BUSY)
- ⚡ Live stage progress (Transcribing → Explaining → Speaking) plus per-stage timing logs
- 🔁 Smart caching: a clip processed once replays instantly
- 🔑 Runs with zero API keys on free engines, upgrades itself automatically when keys are present

## 🛠️ Tech Stack

- **Frontend:** single-page vanilla HTML/CSS/JS, self-hosted fonts
- **Backend:** Python + FastAPI + uvicorn, ffmpeg for audio prep
- **ASR:** Gemini 3.5 Transcribe → Groq whisper-large-v3 → local faster-whisper (offline, no key)
- **Tutor LLM:** Groq (gpt-oss-120b, model auto-discovered per key) → Gemini 3.5 Flash → pollinations.ai → Google / MyMemory Translate
- **Voices:** Microsoft edge-tts neural voices for ta-IN, ml-IN, te-IN, kn-IN
- **Infra:** Docker, deployed on Render free tier

Every fallback is automatic and logged, so the demo never dies on a rate limit: if one engine slows down or fails, the next one takes over and the badge says which one answered.

## 🚀 How to Run

**Easiest: one command with Docker Compose**

```bash
docker compose up --build
```

Open http://localhost:7860 - no keys, no `.env` needed; the app starts on free no-key engines and says so on screen. To turn on the faster engines, copy `.env.example` to `.env`, fill in `GOOGLE_API_KEY` / `GROQ_API_KEY`, and run the same command again.

**Or run it with plain Python** (needs Python 3.10+ and ffmpeg):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend:app --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000 and press the mic or upload a clip.

Optional: create a `.env` (see `.env.example`) with `GOOGLE_API_KEY` and `GROQ_API_KEY` for faster, higher-quality engines. No keys needed to try it.

**Or plain Docker:**

```bash
docker build -t mozhi .
docker run -p 7860:7860 mozhi
```

## 🤖 AI Tools Used & their Contribution

- **Google Gemini 3.5 (Transcribe + Flash):** lecture transcription, tutor explanations, doubt answers
- **Groq:** whisper-large-v3 speech recognition and gpt-oss-120b fast tutor inference
- **Microsoft edge-tts:** the four South Indian neural voices students hear
- **pollinations.ai, Google & MyMemory Translate:** free no-key fallbacks that keep the app usable for anyone
- **Google Antigravity:** AI pair-programming partner for building and debugging the app

## 🎥 See it in action

- Video (YouTube): https://youtu.be/PASTE_VIDEO_ID_HERE
- Live: https://mozhi-lp9x.onrender.com (free tier sleeps when idle; first load can take ~30s to wake)
