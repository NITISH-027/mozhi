"""
Mozhi - voice tutor prototype (Scaler x Wispr Round 2, Education track).
Hindi lecture audio in -> simple explanation out in Tamil / Malayalam / Telugu / Kannada, spoken aloud.

Provider chain (best available is used automatically):
  ASR   : Gemini 3.5 Transcribe (GOOGLE_API_KEY) -> Groq whisper-large-v3 (GROQ_API_KEY) -> local faster-whisper
  Tutor : Groq gpt-oss-120b (GROQ_API_KEY) -> Gemini 3.5 Flash (GOOGLE_API_KEY) -> pollinations.ai -> Google/MyMemory Translate
  TTS   : Microsoft edge-tts, free, no key
"""
import os, io, re, uuid, asyncio, tempfile, subprocess, traceback, logging
logging.basicConfig(level=logging.INFO)
from pathlib import Path

from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
OUT = BASE / "static" / "out"
OUT.mkdir(parents=True, exist_ok=True)

LANGS = {
    "ta": {"name": "Tamil",     "voice": "ta-IN-PallaviNeural"},
    "ml": {"name": "Malayalam", "voice": "ml-IN-SobhanaNeural"},
    "te": {"name": "Telugu",    "voice": "te-IN-ShrutiNeural"},
    "kn": {"name": "Kannada",   "voice": "kn-IN-SapnaNeural"},
}

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except Exception:
    pass


_LAT_BRACKET = re.compile(r"\s*\((?:[A-Za-z][A-Za-z0-9 .,&/+''\-]*)\)")
def clean_tutor_text(text):
    """Plain target-script text: drop English bracket glosses, LaTeX and markdown noise."""
    import re as _re
    t = text
    # LaTeX math -> plain: \frac{P}{Q} -> P/Q, strip $...$ wrappers and leftover commands
    for _ in range(4):
        t = _re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", t)
    t = t.replace("$$", " ").replace("$", "")
    t = _re.sub(r"\\(?:times|div|cdot|implies|rightarrow|leftarrow|le|ge|neq|pm|approx)\b",
                {"times":"x","div":"/","cdot":"x","implies":"->","rightarrow":"->","leftarrow":"<-",
                 "le":"<=","ge":">=","neq":"!=","pm":"+-","approx":"~"}[_re.match(r"\\([a-z]+)", t[max(0,t.find('\\')):]).group(1)] if False else " ", t) if False else t
    t = _re.sub(r"\\times", " x ", t)
    t = _re.sub(r"\\[a-zA-Z]+", " ", t)          # any other \command
    t = t.replace("{", "").replace("}", "").replace("\\", " ")
    # markdown noise
    t = _re.sub(r"[*_`#>]+", "", t)
    # control chars (form feed etc.)
    t = _re.sub(r"[\x00-\x08\x0b-\x1f]", " ", t)
    # English-only bracket glosses like (Wheatstone bridge), (galvanometer)
    t = _LAT_BRACKET.sub("", t)
    # tidy spaces
    t = _re.sub(r"[ \t]{2,}", " ", t)
    t = _re.sub(r" +([,.;!?])", r"\1", t)
    return t.strip()

def speechify(text):
    """TTS-only: make math read naturally when spoken. P/Q = R/S -> P by Q equals R by S. Display text is untouched."""
    import re as _re
    t = text
    t = _re.sub(r"([A-Za-z0-9])\s*/\s*([A-Za-z0-9])", r"\1 by \2", t)
    t = _re.sub(r"\s*=\s*", " equals ", t)
    t = _re.sub(r"\s{2,}", " ", t)
    return t.strip()

CACHE_V = 2  # bump when text/audio cleanup changes; stale caches get their voice regenerated

def _mono():
    import time
    return time.monotonic()

def _call_timed(fn, seconds, what):
    """Hard timeout for a blocking provider call. On timeout the worker thread is abandoned
    (Python cannot kill threads) and TimeoutError raises, so a hung provider fails fast and
    the caller falls back instead of waiting a minute."""
    import concurrent.futures
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn)
    try:
        return fut.result(timeout=seconds)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

PROVIDER_TIMEOUT = 25  # seconds per external call on the hot path

def _gemini_client():
    """Gemini client that fails fast: SDK-internal retry/backoff disabled (our dispatcher owns retries)
    and an HTTP-level timeout backs up the outer hard cap."""
    from google import genai
    try:
        from google.genai import types
        http_options = types.HttpOptions(
            timeout=PROVIDER_TIMEOUT * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),  # no hidden 429 backoff inside the call
        )
        return genai.Client(api_key=GOOGLE_API_KEY, http_options=http_options)
    except Exception:
        logging.warning("gemini client: this SDK version rejects http_options - plain client")
        return genai.Client(api_key=GOOGLE_API_KEY)

def _safe_gemini_config(cfg):
    """google-genai versions differ in which GenerateContentConfig keys they accept
    (e.g. transcription_config exists in none we tested, thinking_config only in newer ones).
    Validate against the INSTALLED SDK schema and drop unsupported keys instead of crashing
    with a pydantic ValidationError."""
    if not cfg:
        return {}
    try:
        from google.genai import types
        types.GenerateContentConfig(**cfg)
        return cfg
    except Exception:
        pass
    for drop_key in ("automatic_function_calling", "thinking_config"):
        cfg = {k: v for k, v in cfg.items() if k != drop_key}
        try:
            from google.genai import types
            types.GenerateContentConfig(**cfg)
            logging.warning("gemini config: SDK rejects %s - calling without it", drop_key)
            return cfg
        except Exception:
            pass
    logging.warning("gemini config: this google-genai version rejects the config - calling with no config")
    return {}

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
HINDI_PROMPT = os.environ.get("HINDI_PROMPT",
    "यह विद्यालयीन विज्ञान का हिन्दी व्याख्यान है। इसमें ओम का नियम, विभवांतर, विद्युत धारा, प्रतिरोध, "
    "वोल्ट, एम्पीयर, चालक, परिपथ, रासायनिक अभिक्रिया और जैविक प्रक्रिया जैसे तकनीकी शब्द आते हैं।")
CACHE = BASE / "static" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

_whisper = None
def transcribe_local(audio_path):
    global _whisper
    from faster_whisper import WhisperModel
    import asr_pipeline
    if _whisper is None:
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    text, info = asr_pipeline.transcribe_file(_whisper, audio_path, work_dir=str(OUT))
    return text, {"engine": f"Whisper {WHISPER_MODEL} + Mozhi pipeline (local, offline, free)",
                  "real": True, "pipeline": info}

def transcribe_gemini(audio_path):
    client = _gemini_client()
    def _go():
        f = client.files.upload(file=audio_path)
        r = client.models.generate_content(
            model="gemini-3.5-transcribe",
            contents=[f, "Transcribe this Hindi lecture audio verbatim, in Devanagari script. Output only the transcript."],
            config=_safe_gemini_config({}),
        )
        return r.text.strip()
    text = _call_timed(_go, PROVIDER_TIMEOUT, "gemini-asr")
    return text, {"engine": "Gemini 3.5 Transcribe (Google free tier)", "real": True}

def transcribe_groq(audio_path):
    import requests
    with open(audio_path, "rb") as fh:
        r = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": (Path(audio_path).name, fh, "audio/wav")},
            data={"model": "whisper-large-v3", "language": "hi"},
            timeout=30,
        )
    r.raise_for_status()
    return r.json()["text"].strip(), {"engine": "Whisper large-v3 (Groq free tier)", "real": True}

def transcribe(audio_path):
    t0 = _mono()
    if GOOGLE_API_KEY:
        try:
            out = transcribe_gemini(audio_path)
            logging.info("provider gemini-asr OK in %.1fs", _mono() - t0)
            return out
        except Exception:
            logging.exception("provider gemini-asr FAILED after %.1fs - falling back to groq", _mono() - t0)
    t0 = _mono()
    if GROQ_API_KEY:
        try:
            out = transcribe_groq(audio_path)
            logging.info("provider groq-asr OK in %.1fs", _mono() - t0)
            return out
        except Exception:
            logging.exception("provider groq-asr FAILED after %.1fs - falling back to local whisper", _mono() - t0)
    t0 = _mono()
    out = transcribe_local(audio_path)
    logging.info("provider local-whisper-asr OK in %.1fs", _mono() - t0)
    return out

def _gemini_call_with_guard(client, prompt, min_chars, what):
    """Call gemini-3.5-flash with room to think AND write. max_output_tokens covers thinking tokens too,
    so a small cap truncates the visible answer (Indic scripts are token-dense). Retry once with a bigger
    budget; raise if still unusable so the caller falls back to the keyless path instead of showing junk."""
    attempts = [(_safe_gemini_config(c), t) for c, t in [
        ({"max_output_tokens": 1500, "thinking_config": {"thinking_budget": 0},
          "automatic_function_calling": {"disable": True}}, 12),
    ]]
    last_len, last_finish = 0, "?"
    for cfg, attempt_timeout in attempts:
        r = _call_timed(lambda: client.models.generate_content(model="gemini-3.5-flash", contents=prompt, config=cfg),
                        attempt_timeout, f"gemini-{what}")
        try:
            text = (r.text or "").strip()
        except Exception:
            text = ""
        finish = "?"
        try:
            finish = str(r.candidates[0].finish_reason)
        except Exception:
            pass
        last_len, last_finish = len(text), finish
        if len(text) >= min_chars and "MAX_TOKENS" not in finish:
            return text
        logging.warning("gemini %s unusable (len=%d, finish=%s) - retrying with bigger budget", what, len(text), finish)
    raise RuntimeError(f"Gemini {what} unusable after retry (last len={last_len}, finish={last_finish}) - falling back to keyless path")

def explain_gemini(transcript, lang_code):
    client = _gemini_client()
    lang_name = LANGS[lang_code]["name"]
    prompt = (
        f"You are a friendly school tutor for South Indian students who heard this Hindi lecture transcript. "
        f"Explain the lesson in simple {lang_name}, in 6-10 short sentences, like a patient teacher. "
        f"Write technical terms transliterated in the target script only - never add English in brackets. Write formulas as plain text like P/Q = R/S, never LaTeX or markdown. "
        f"Start directly with the explanation - no headings, no notes about the transcript, no translation notes. "
        f"Do not add topics that are not in the transcript. Never repeat the same word or phrase - every sentence must add new information.\n\nHindi transcript:\n{transcript}"
    )
    text = _gemini_call_with_guard(client, prompt, 120, "explain")
    return text, {"engine": "Gemini 3.5 Flash (Google free tier)", "real": True, "mode": "tutor explanation"}

_TR_LOCK = __import__("threading").Lock()
_TR_LAST = [0.0]
def _throttled_translate(tr_obj, text, min_gap=0.35):
    """Google/MyMemory free endpoints cap ~5 req/s per IP (and Render shares egress IPs).
    Serialize and space calls so we never burst over the limit."""
    import time as _t
    with _TR_LOCK:
        wait = _TR_LAST[0] + min_gap - _t.monotonic()
        if wait > 0:
            _t.sleep(wait)
        try:
            return tr_obj.translate(text)
        finally:
            _TR_LAST[0] = _t.monotonic()

def explain_translate(transcript, lang_code):
    from deep_translator import GoogleTranslator, MyMemoryTranslator
    try:
        chunks = [transcript[i:i+4500] for i in range(0, len(transcript), 4500)]
        out = [_throttled_translate(GoogleTranslator(source="hi", target=lang_code), c) for c in chunks]
        return " ".join(out).strip(), {"engine": "Google Translate (free, no key)", "real": True,
                      "mode": "direct translation - add GOOGLE_API_KEY for tutor-style simplification"}
    except Exception:
        pass
    import re, time
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", transcript) if s.strip()]
    # hard-split any over-long sentence at word boundaries (MyMemory caps at 500 chars)
    chopped = []
    for s in sents:
        while len(s) > 440:
            cut = s.rfind(" ", 0, 440)
            if cut < 100:
                cut = 440
            chopped.append(s[:cut]); s = s[cut:]
        if s:
            chopped.append(s)
    sents = chopped
    tr = MyMemoryTranslator(source="hi-IN", target={"ta":"ta-IN","ml":"ml-IN","te":"te-IN","kn":"kn-IN"}[lang_code])
    parts, buf = [], ""
    for s in sents:
        if len(buf) + len(s) > 450:
            parts.append(_throttled_translate(tr, buf, min_gap=1.2)); buf = s
        else:
            buf = (buf + " " + s).strip()
    if buf:
        parts.append(_throttled_translate(tr, buf, min_gap=1.2))
    return " ".join(parts).strip(), {"engine": "MyMemory Translate (free, no key)", "real": True,
                  "mode": "direct translation - add GOOGLE_API_KEY for tutor-style simplification"}

_GROQ_MODELS = None
_GROQ_MODEL_PREFS = ("llama-3.3-70b", "llama-3.1-70b", "gpt-oss-120b", "gpt-oss-20b", "qwen", "llama-3.3", "llama", "gemma", "mixtral")

def _groq_chat_models():
    """Chat models actually served for this key, best first. Cached per process; safe default if listing fails."""
    global _GROQ_MODELS
    if _GROQ_MODELS:
        return _GROQ_MODELS
    import requests
    ids = []
    try:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {GROQ_API_KEY}"}, timeout=15)
        r.raise_for_status()
        ids = [m.get("id", "") for m in r.json().get("data", [])]
    except Exception:
        logging.exception("groq model list failed - using built-in preference order")
    chat = [i for i in ids if not any(b in i.lower() for b in ("whisper", "tts", "guard", "playai", "moderation"))]
    ordered = []
    for pref in _GROQ_MODEL_PREFS:
        ordered += [i for i in chat if pref in i.lower() and i not in ordered]
    ordered += [i for i in chat if i not in ordered]
    if not ordered:
        ordered = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]
    logging.info("groq chat models available: %s", ordered[:5])
    _GROQ_MODELS = ordered
    return _GROQ_MODELS

def _groq_chat(prompt, max_tokens, what):
    """One Groq chat completion; on 404 (model retired) tries the next available model. Logs response bodies on failure."""
    import requests
    models = _groq_chat_models()
    last = None
    for model in list(models)[:4]:
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": max_tokens, "temperature": 0.4},
                timeout=30,
            )
            if r.status_code == 404:
                logging.warning("groq %s: model %s not served (404) - trying next; body: %s", what, model, r.text[:200])
                last = RuntimeError(f"groq model {model} not served (404)")
                continue
            if r.status_code >= 400:
                logging.error("groq %s: model %s HTTP %d; body: %s", what, model, r.status_code, r.text[:300])
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            if model != models[0]:
                models.insert(0, models.pop(models.index(model)))  # stick the working model first
            return text, model
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(f"groq unreachable: {e}")
    raise last or RuntimeError("no groq chat model available")

def explain_groq(transcript, lang_code):
    """Tutor step via Groq's Llama-class model (fast inference, free tier) - primary when a Groq key exists."""
    lang_name = LANGS[lang_code]["name"]
    prompt = (
        f"You are a friendly school tutor for South Indian students who heard this Hindi lecture transcript. "
        f"Explain the lesson in simple {lang_name}, in 6-10 short sentences, like a patient teacher. "
        f"Write technical terms transliterated in the target script only - never add English in brackets. Write formulas as plain text like P/Q = R/S, never LaTeX or markdown. "
        f"Start directly with the explanation - no headings, no notes about the transcript. Never repeat the same word or phrase. "
        f"Do not add topics that are not in the transcript.\n\nHindi transcript:\n{transcript}"
    )
    text, model = _groq_chat(prompt, 1200, "explain")
    if len(text) < 120:
        raise RuntimeError(f"groq tutor answer too short ({len(text)} chars)")
    return text, {"engine": f"{model} via Groq (free tier)", "real": True, "mode": "tutor explanation"}

def doubt_groq(lecture_transcript, doubt, lang_code):
    """Doubt answering via Groq - primary when a Groq key exists."""
    lang_name = LANGS[lang_code]["name"]
    prompt = (
        f"You are a patient school tutor. A student heard a Hindi lecture and asked a doubt. "
        f"Answer in simple {lang_name}, in 2-4 short sentences, like a teacher. Write technical terms "
        f"transliterated in the target script only - never add English in brackets. Write formulas as plain "
        f"text like P/Q = R/S, never LaTeX or markdown. Never repeat the same word or phrase. "
        f"If the doubt is unrelated to the lecture, say so politely in {lang_name} and answer briefly anyway."
        f"\n\nLecture transcript:\n{lecture_transcript}\n\nStudent's doubt:\n{doubt}"
    )
    text, model = _groq_chat(prompt, 600, "doubt")
    if len(text) < 40:
        raise RuntimeError(f"groq doubt answer too short ({len(text)} chars)")
    return text, {"engine": f"{model} via Groq (free tier)", "real": True, "mode": "tutor answer"}

def explain_llm(transcript, lang_code):
    """No-key LLM tutor step via pollinations.ai (free anonymous tier).
    Sends the transcript to a third party; used only when no GOOGLE_API_KEY is set."""
    import json as _json, urllib.request
    lang_name = LANGS[lang_code]["name"]
    prompt = (
        "You are a friendly school tutor for South Indian students. Below is a Hindi transcript of a "
        "school science lecture. The transcript has small speech-to-text errors - silently correct them "
        "from context.\n"
        f"Explain the lesson in simple {lang_name} for a class-10 student, in 6-9 short sentences, like a "
        "patient teacher. Write technical terms transliterated in the target script only - never add "
        "English in brackets. Write formulas as plain text like P/Q = R/S, never LaTeX or markdown. "
        "Do not add topics that are not in the transcript. Never repeat the same word or phrase - every "
        "sentence must add new information. Write ONLY the explanation in "
        f"{lang_name}, no headings, no English commentary.\n\nHindi transcript:\n" + transcript
    )
    body = _json.dumps({"model": "openai", "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://text.pollinations.ai/openai", data=body,
                                 headers={"Content-Type": "application/json"})
    r = _json.load(urllib.request.urlopen(req, timeout=20))
    text = r["choices"][0]["message"]["content"].strip()
    if len(text) < 40:
        raise RuntimeError("llm returned too little")
    return text, {"engine": "LLM tutor via pollinations.ai (free, no key; transcript sent to third party)",
                  "real": True, "mode": "tutor explanation"}

def explain(transcript, lang_code):
    import concurrent.futures as _cf
    if GROQ_API_KEY:
        t0 = _mono()
        try:
            out = explain_groq(transcript, lang_code)
            logging.info("provider groq-tutor OK in %.1fs", _mono() - t0)
            return out
        except Exception:
            logging.exception("provider groq-tutor FAILED after %.1fs - falling back to gemini", _mono() - t0)
    if GOOGLE_API_KEY:
        t0 = _mono()
        try:
            out = explain_gemini(transcript, lang_code)
            logging.info("provider gemini-tutor OK in %.1fs", _mono() - t0)
            return out
        except _cf.TimeoutError:
            logging.exception("provider gemini-tutor FAILED after %.1fs (timeout) - falling back to next provider", _mono() - t0)
        except Exception:
            logging.exception("provider gemini-tutor FAILED after %.1fs - falling back to next provider", _mono() - t0)
    if os.environ.get("VAA_NO_LLM", "0") != "1":
        import time as _time
        for _attempt in range(2):
            t0 = _mono()
            try:
                out = explain_llm(transcript, lang_code)
                logging.info("provider pollinations-tutor OK in %.1fs", _mono() - t0)
                return out
            except Exception:
                logging.exception("provider pollinations-tutor FAILED after %.1fs (attempt %d/2)", _mono() - t0, _attempt + 1)
                _time.sleep(3)
    try:
        out = explain_translate(transcript, lang_code)
        logging.info("provider translate-tutor OK")
        return out
    except Exception:
        logging.exception("provider translate-tutor FAILED - all engines exhausted")
    return ("All explanation engines are busy right now. Please wait a minute and try again.", {
        "engine": "none - all providers busy", "real": False, "mode": "temporary failure"})

def transcribe_doubt(audio_path):
    """Doubt audio ASR with language auto-detection (doubts may be in the student's own language, Hindi or English).
    Prefers Groq (no download, no RAM); local whisper is the no-key fallback and stays small via WHISPER_MODEL."""
    if GROQ_API_KEY:
        try:
            import requests
            with open(audio_path, "rb") as fh:
                r = requests.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                    files={"file": (Path(audio_path).name, fh, "audio/wav")},
                    data={"model": "whisper-large-v3", "response_format": "verbose_json"},  # no language param = auto-detect
                    timeout=30,
                )
            r.raise_for_status()
            j = r.json()
            lang = j.get("language", "?")
            return j["text"].strip(), {"engine": f"Whisper large-v3 (Groq free tier, auto-detected: {lang})",
                                       "real": True, "detected_language": lang}
        except Exception:
            traceback.print_exc()
    global _whisper
    from faster_whisper import WhisperModel
    if _whisper is None:
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    segments, info = _whisper.transcribe(audio_path, vad_filter=True, beam_size=5)
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, {"engine": f"Whisper {WHISPER_MODEL} local (auto-detected: {info.language})", "real": True,
                  "detected_language": info.language}

def doubt_gemini(lecture_transcript, doubt, lang_code):
    client = _gemini_client()
    lang_name = LANGS[lang_code]["name"]
    prompt = (
        f"You are a patient school tutor. A student heard a Hindi lecture and asked a doubt. "
        f"Answer in simple {lang_name}, in 2-4 short sentences, like a teacher. Write technical terms "
        f"transliterated in the target script only - never add English in brackets. Write formulas as plain "
        f"text like P/Q = R/S, never LaTeX or markdown. Never repeat the same word or phrase. If the doubt is unrelated to the lecture, say so "
        f"politely in {lang_name} and answer briefly anyway.\n\nLecture transcript:\n{lecture_transcript}"
        f"\n\nStudent's doubt:\n{doubt}"
    )
    text = _gemini_call_with_guard(client, prompt, 60, "doubt")
    return text, {"engine": "Gemini 3.5 Flash (Google free tier)", "real": True, "mode": "tutor answer"}

def doubt_llm(lecture_transcript, doubt, lang_code):
    """No-key LLM doubt answering via pollinations.ai (free anonymous tier; text sent to third party)."""
    import json as _json, urllib.request
    lang_name = LANGS[lang_code]["name"]
    prompt = (
        "You are a patient school tutor for South Indian students. A student heard a Hindi science "
        "lecture and asked a doubt. The transcript and doubt may contain small speech-to-text errors - "
        "silently correct them from context.\n"
        f"Answer in simple {lang_name} for a class-10 student, in 2-4 short sentences, like a patient "
        "teacher. Write technical terms transliterated in the target script only - never add English in "
        "brackets. Write formulas as plain text like P/Q = R/S, never LaTeX or markdown. "
        "Never repeat the same word or phrase. If the doubt is unrelated to the lecture, say so "
        f"politely in {lang_name} and still answer briefly. Write ONLY the answer in {lang_name}, no "
        "headings, no English commentary.\n\nLecture transcript:\n" + lecture_transcript +
        "\n\nStudent's doubt:\n" + doubt
    )
    body = _json.dumps({"model": "openai", "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://text.pollinations.ai/openai", data=body,
                                 headers={"Content-Type": "application/json"})
    r = _json.load(urllib.request.urlopen(req, timeout=20))
    text = r["choices"][0]["message"]["content"].strip()
    if len(text) < 10:
        raise RuntimeError("llm returned too little")
    return text, {"engine": "LLM tutor via pollinations.ai (free, no key; text sent to third party)",
                  "real": True, "mode": "tutor answer"}

def answer_doubt(lecture_transcript, doubt, lang_code):
    import concurrent.futures as _cf
    if GROQ_API_KEY:
        t0 = _mono()
        try:
            out = doubt_groq(lecture_transcript, doubt, lang_code)
            logging.info("provider groq-doubt OK in %.1fs", _mono() - t0)
            return out
        except Exception:
            logging.exception("provider groq-doubt FAILED after %.1fs - falling back to gemini", _mono() - t0)
    if GOOGLE_API_KEY:
        t0 = _mono()
        try:
            out = doubt_gemini(lecture_transcript, doubt, lang_code)
            logging.info("provider gemini-doubt OK in %.1fs", _mono() - t0)
            return out
        except _cf.TimeoutError:
            logging.exception("provider gemini-doubt FAILED after %.1fs (timeout) - falling back to next provider", _mono() - t0)
        except Exception:
            logging.exception("provider gemini-doubt FAILED after %.1fs - falling back to next provider", _mono() - t0)
    if os.environ.get("VAA_NO_LLM", "0") != "1":
        import time as _time
        for _attempt in range(2):
            t0 = _mono()
            try:
                out = doubt_llm(lecture_transcript, doubt, lang_code)
                logging.info("provider pollinations-doubt OK in %.1fs", _mono() - t0)
                return out
            except Exception:
                logging.exception("provider pollinations-doubt FAILED after %.1fs (attempt %d/2)", _mono() - t0, _attempt + 1)
                _time.sleep(3)
    logging.error("all doubt engines exhausted")
    return ("All answer engines are busy right now. Please wait a minute and ask again.", {
        "engine": "none - all providers busy", "real": False, "mode": "temporary failure"})

async def tts(text, lang_code, out_path):
    logging.info("tts input [%s]: %s", lang_code, text[:160])
    import edge_tts
    voice = LANGS[lang_code]["voice"]
    await asyncio.wait_for(edge_tts.Communicate(text, voice).save(str(out_path)), timeout=45)
    return {"engine": f"Microsoft {voice} (edge-tts, free)", "real": True}

app = FastAPI(title="Mozhi")
PIPE_LOCK = asyncio.Lock()  # one heavy pipeline run at a time; small-memory hosts OOM on concurrent ASR
PROGRESS = {}  # run_id -> current stage, for the UI's live stage text

def _stage(run_id, stage, prev=None, t0=None):
    if run_id:
        PROGRESS[run_id] = stage
    if t0 is not None and prev:
        logging.info("run %s stage %s took %.1fs", run_id or "-", prev, __import__("time").monotonic() - t0)
    return __import__("time").monotonic()
    if run_id:
        PROGRESS[run_id] = stage
    if t0 is not None:
        logging.info("run %s stage %s took %.1fs", run_id or "-", stage, __import__("time").monotonic() - t0)
    return __import__("time").monotonic()

def _chain_tutor():
    """Footer chain text: names the tutor engines in the order they are actually tried."""
    groq = None
    if GROQ_API_KEY:
        try:
            groq = _GROQ_MODELS[0] if _GROQ_MODELS else None  # discovered on first tutor call
        except Exception:
            groq = None
    parts = []
    if GROQ_API_KEY:
        parts.append(f"{groq} via Groq" if groq else "Groq Llama-class (model auto-detected on first run)")
    if GOOGLE_API_KEY:
        parts.append("Gemini 3.5 Flash")
    if not parts:
        return "LLM tutor via pollinations.ai (free, no key; Google/MyMemory Translate fallback)"
    parts.append("pollinations.ai")
    return " -> ".join(parts)

@app.get("/api/status")
def status():
    chain = {
        "asr": ("Gemini 3.5 Transcribe, falls back to Groq whisper-large-v3" if GROQ_API_KEY else "Gemini 3.5 Transcribe") if GOOGLE_API_KEY else ("Groq whisper-large-v3" if GROQ_API_KEY else f"Whisper {WHISPER_MODEL} local"),
        "tutor": _chain_tutor(),
        "tts": "Microsoft edge-tts",
        "keys": {"google": bool(GOOGLE_API_KEY), "groq": bool(GROQ_API_KEY)},
    }
    return {"languages": {k: v["name"] for k, v in LANGS.items()}, "chain": chain}

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB cap

@app.post("/api/explain")
async def api_explain(audio: UploadFile, language: str = Form("ta"), run_id: str = Form("")):
    if language not in LANGS:
        return JSONResponse({"error": "Unknown language."}, status_code=400)
    raw = await audio.read()
    if not raw:
        return JSONResponse({"error": "That file is empty - choose an audio recording."}, status_code=400)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "File too large - keep the clip under 25 MB."}, status_code=413)
    tmp = BASE / "static" / "out" / f"in_{uuid.uuid4().hex[:8]}.wav"
    tmp.write_bytes(raw)
    wav = tmp.with_suffix(".16k.wav")
    conv = subprocess.run(["ffmpeg", "-y", "-i", str(tmp), "-ar", "16000", "-ac", "1", "-map_metadata", "-1", "-bitexact", str(wav)],
                          capture_output=True)
    if conv.returncode != 0 or not wav.exists() or wav.stat().st_size < 3200:
        tmp.unlink(missing_ok=True); wav.unlink(missing_ok=True)
        return JSONResponse({"error": "Could not read that as audio - upload mp3, m4a or wav."}, status_code=400)
    try:
        import hashlib
        cache_key = hashlib.md5(wav.read_bytes()).hexdigest() + "_" + language
        cache_file = CACHE / (cache_key + ".json")
        if cache_file.exists():
            try:
                cached = __import__("json").loads(cache_file.read_text(encoding="utf-8"))
                audio_file = BASE / cached["audio_url"].lstrip("/")
                cached["explanation"] = clean_tutor_text(cached.get("explanation", ""))
                cached["meta"]["cache"] = {"real": True, "note": "served from cache; same clip processed before by the real engines"}
                if not audio_file.exists() or cached.get("v") != CACHE_V:
                    # stale voice (pre-cleanup build) or missing file: re-speak the cleaned text, never serve old audio
                    mp3 = OUT / f"tts_{uuid.uuid4().hex[:8]}.mp3"
                    tts_meta = await tts(speechify(cached["explanation"][:1800]), language, mp3)
                    cached["audio_url"] = "/" + mp3.relative_to(BASE).as_posix()
                    cached["meta"]["tts"] = tts_meta
                cached["v"] = CACHE_V
                cache_tmp = cache_file.with_suffix(".tmp")
                cache_tmp.write_text(__import__("json").dumps(cached, ensure_ascii=False), encoding="utf-8")
                os.replace(cache_tmp, cache_file)
                return cached
            except Exception:
                pass
            cache_file.unlink(missing_ok=True)  # corrupt or stale cache: drop and recompute
        async with PIPE_LOCK:
            t = _stage(run_id, "transcribing")
            try:
                transcript, asr_meta = await asyncio.to_thread(transcribe, str(wav))
            except Exception as e:
                traceback.print_exc()
                return JSONResponse({"error": f"Transcription engine failed ({type(e).__name__}: {e}) - try a shorter or clearer clip."}, status_code=502)
            if not transcript:
                return JSONResponse({"error": "No Hindi speech detected in this clip."}, status_code=422)
            t = _stage(run_id, "explaining", "transcribing", t)
            try:
                explanation, tutor_meta = await asyncio.to_thread(explain, transcript, language)
                explanation = clean_tutor_text(explanation)
            except Exception as e:
                traceback.print_exc()
                return JSONResponse({"error": f"Explanation engine failed ({type(e).__name__}: {e}) - try again in a moment."}, status_code=502)
            t = _stage(run_id, "speaking", "explaining", t)
            mp3 = OUT / f"tts_{uuid.uuid4().hex[:8]}.mp3"
            try:
                tts_meta = await tts(speechify(explanation[:1800]), language, mp3)
            except Exception as e:
                traceback.print_exc()
                return JSONResponse({"error": f"Voice engine failed ({type(e).__name__}: {e}) - try again in a moment."}, status_code=502)
        result = {
            "transcript": transcript,
            "explanation": explanation,
            "audio_url": "/" + mp3.relative_to(BASE).as_posix(),
            "language": LANGS[language]["name"],
            "meta": {"asr": asr_meta, "tutor": tutor_meta, "tts": tts_meta},
            "v": CACHE_V,
        }
        _stage(run_id, "done", "speaking", t)
        cache_tmp = cache_file.with_suffix(".tmp")
        cache_tmp.write_text(__import__("json").dumps(result, ensure_ascii=False), encoding="utf-8")
        os.replace(cache_tmp, cache_file)  # atomic: a crash never leaves a half-written cache
        return result
    finally:
        tmp.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)

@app.post("/api/doubt")
async def api_doubt(audio: UploadFile, language: str = Form("ta"), context: str = Form(""), run_id: str = Form("")):
    if language not in LANGS:
        return JSONResponse({"error": "Unknown language."}, status_code=400)
    raw = await audio.read()
    if not raw:
        return JSONResponse({"error": "That recording is empty - speak your doubt after the beep."}, status_code=400)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "Recording too large - keep the doubt short."}, status_code=413)
    tmp = BASE / "static" / "out" / f"in_{uuid.uuid4().hex[:8]}.wav"
    tmp.write_bytes(raw)
    wav = tmp.with_suffix(".16k.wav")
    conv = subprocess.run(["ffmpeg", "-y", "-i", str(tmp), "-ar", "16000", "-ac", "1", "-map_metadata", "-1", "-bitexact", str(wav)],
                          capture_output=True)
    if conv.returncode != 0 or not wav.exists() or wav.stat().st_size < 3200:
        tmp.unlink(missing_ok=True); wav.unlink(missing_ok=True)
        return JSONResponse({"error": "Could not read that recording - try again."}, status_code=400)
    try:
        async with PIPE_LOCK:
            t = _stage(run_id, "hearing")
            try:
                doubt_text, asr_meta = await asyncio.to_thread(transcribe_doubt, str(wav))
            except Exception as e:
                return JSONResponse({"error": f"Could not transcribe the doubt ({type(e).__name__}: {e}) - try again."}, status_code=502)
            if not doubt_text:
                return JSONResponse({"error": "Could not hear a question in that recording - speak a little longer."}, status_code=422)
            t = _stage(run_id, "answering", "hearing", t)
            try:
                answer, tutor_meta = await asyncio.to_thread(answer_doubt, context[:6000], doubt_text, language)
                answer = clean_tutor_text(answer)
            except Exception:
                return JSONResponse({"error": "The doubt-answering brain is unavailable right now (free tier quota) - try again in a minute.", "doubt_text": doubt_text}, status_code=502)
            t = _stage(run_id, "speaking", "answering", t)
            mp3 = OUT / f"tts_{uuid.uuid4().hex[:8]}.mp3"
            try:
                tts_meta = await tts(speechify(answer[:1800]), language, mp3)
            except Exception as e:
                traceback.print_exc()
                return JSONResponse({"error": f"Voice engine failed ({type(e).__name__}: {e}) - try again in a moment."}, status_code=502)
        _stage(run_id, "done", "speaking", t)
        return {
            "doubt_text": doubt_text,
            "answer": answer,
            "audio_url": "/" + mp3.relative_to(BASE).as_posix(),
            "language": LANGS[language]["name"],
            "meta": {"asr": asr_meta, "tutor": tutor_meta, "tts": tts_meta},
        }
    finally:
        tmp.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)

@app.get("/api/progress")
def api_progress(run_id: str = ""):
    return {"stage": PROGRESS.get(run_id, "")}

@app.get("/")
def root():
    return FileResponse(BASE / "static" / "index.html")

app.mount("/static", StaticFiles(directory=BASE / "static", html=False), name="static")
