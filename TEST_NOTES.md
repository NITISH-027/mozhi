# TEST_NOTES - measured findings from the feasibility test and prototype build

Date: 2026-11-29. Everything below was measured on the build box (1 slow CPU core, 2 GB RAM)
or taken from the cited vendor page. What is mocked vs real in the demo screenshots is listed at the end.

## 1. Hindi lecture audio -> text (ASR) options

| Option | Cost | Measured / published accuracy | Source |
| --- | --- | --- | --- |
| Gemini 3.5 Transcribe (`gemini-3.5-transcribe`) | Free tier (Google AI Studio key) | hi-IN supported, custom vocabulary up to 1000 terms (best for technical terms), 1h max file | https://aistudio.google.com/docs/models/gemini-3.5-transcribe |
| Groq `whisper-large-v3` | Free tier: 20 req/min, 2000 req/day, 7200 audio-sec/hour | Vendor-stated WER 10.3% (multilingual avg, not Hindi-specific) | https://console.groq.com/docs/speech-to-text |
| Sarvam Saaras v4 (`saaras:v4`, mode=transcribe) | Rs 100 free credits on signup, then Rs 0.49/min | Vendor-stated Hindi WER 11.81% on VISTAAR; built for Indian accents and Hindi-English code-mixing (what real Indian lectures actually sound like) | https://docs.sarvam.ai/api/getting-started/models/saarika , https://docs.sarvam.ai/api/getting-started/pricing |
| Whisper small, local offline (prototype default) | Free, no key | MEASURED, see below: meaning survives, spelling-level errors; weak on technical terms unless prompted | this file |
| Collabora `faster-whisper-large-v2-hindi` (CT2, Hindi fine-tuned) | Free, needs ~2+ GB RAM server | Publisher claims ~5% WER on FLEURS Hindi (fine-tuned large-v2); not loadable on the 2 GB build box, so UNVERIFIED by me | https://huggingface.co/collabora/faster-whisper-large-v2-hindi , https://www.collabora.com/news-and-blog/news-and-events/breaking-language-barriers-20-moving-closer-production-ready-hindi-asr.html |

### Measured: Whisper small (int8, CPU) on real recorded Hindi

Dataset: Google FLEURS `hi_in` validation split (real recorded read speech), first 4 clips,
punctuation-normalized WER via jiwer:

- clip 0 (12.2s): WER 0.43
- clip 1 (10.3s): WER 0.63
- clip 2 (21.4s): WER 0.35
- clip 3 (6.4s): WER 0.55

Inspection: the errors are almost all spelling/schwa-level, e.g. ref "सब्जियों और मांस विशेष
रूप से सूअर का मांस" vs hyp "सबजियो और मास विषेश रूप से सूर का मास". Meaning is preserved in
nearly every clip, so downstream translation still works. Raw WER overstates the damage, but
orthography is genuinely weak. (Full ref/hyp pairs in /tmp/wer_results.jsonl during build.)

### Measured: Whisper small on a technical Hindi lecture clip

Input: synthetic NCERT-style Ohm's law lecture (45 s, edge-tts hi-IN-SwaraNeural - synthetic
voice, marked as such; no legally-downloadable real Hindi lecture clip was reachable from the
build box: YouTube blocked, archive.org had no technical Hindi lectures).

- WITHOUT prompt: badly garbled - "ओम का नियम" became "आँँँका नियम", "विभवांतर" -> "विब्वान्तर",
  "प्रतिरोध" -> "प्रती रोद". Unusable for a demo.
- WITH a Hindi technical initial_prompt (shipped in backend.py as HINDI_PROMPT): "ओम का नियम",
  "प्रतिरोध", "विभवांतर" (as भिज्विबवांतर once) now correct. Remaining errors: "धारा" -> "दारा",
  "बैटरी" -> "बेट्री", "छह" -> "चै". Usable but visibly imperfect.
- Latency on the slow build box: ~37-90 s for a 45 s clip. A real server (4 cores) is roughly
  5-10x faster; Gemini/Groq are seconds.

Conclusion: for the hackathon demo, use a free Google AI Studio key (Gemini 3.5 Transcribe +
Flash): best quality, free, one key covers ASR + tutor. Local Whisper small is the honest
zero-key fallback. If a bigger server is available, the Collabora Hindi large-v2 CT2 model is
worth testing (UNVERIFIED here).

## 2. Hindi -> Tamil/Malayalam/Telugu/Kannada explanation step

- With GOOGLE_API_KEY: Gemini 3.5 Flash, tutor-style simplification in the chosen language,
  technical terms kept in English brackets. Free tier. (Code shipped; needs his key - UNTESTED
  with a live key since agents do not create accounts.)
- Zero-key fallback: Google Translate (deep-translator) RATE-LIMITED the datacenter IP on the
  first request, so the app falls back to MyMemory Translate (free, no key). MyMemory output
  was real and mostly good: Tamil "ஓமின் விதி", Malayalam "ഓമിന്റെ നിയമം" both correct.
  Known defect: the ASR garble "चै" (for छह, six) was translated as Tamil "நான்கு" (four) in
  the Tamil demo; the Malayalam run got "6 ഓം" right. Root cause is ASR, not translation.

## 3. Voice out (TTS)

Microsoft edge-tts, free, no key. Voices shipped: ta-IN-PallaviNeural, ml-IN-SobhanaNeural,
te-IN-ShrutiNeural, kn-IN-SapnaNeural (kannada voice name from the standard edge-tts list).
Generated real audio for all four languages; Tamil clip 35 s, plays in the browser.
Alternative paid: Sarvam Bulbul v3, Rs 3.00 per 1000 chars (https://www.sarvam.ai/api-pricing).

## 4. Architecture (buildable and built in one day)

Single FastAPI service (backend.py) + one HTML page (static/index.html):
upload/record Hindi clip -> ffmpeg to 16 kHz mono -> ASR (Gemini key | Groq key | local Whisper
small, first available wins) -> explain/translate (Gemini Flash | MyMemory) -> edge-tts mp3 ->
transcript + explanation + audio shown with per-component REAL badges naming the engine.
MD5 cache makes the demo clip instant on repeat runs. Dockerfile included for Hugging Face
Spaces free CPU deployment; README has the steps.

## 5. Real vs mocked in the demo screenshots

- REAL: Whisper small transcription of the demo clip (computed once, cached; engine name shown).
- REAL: MyMemory translations (ta/ml/te/kn), generated live during the build.
- REAL: edge-tts audio for all four languages; the player in the screenshots is playing them.
- MOCKED/NOT PRESENT: nothing in the screenshots is mocked. The Gemini tutor path is coded but
  untested (needs his free key); the UI shows an orange note "add free Gemini key for
  tutor-style simplification" whenever the fallback translator answered.
- The demo lecture clip is SYNTHETIC Hindi TTS (marked in this file and README) because no real
  Hindi lecture clip was legally downloadable from the build box. He should record or download
  one real lecture clip on his phone for the actual submission demo.

## 6. Accuracy optimization round, measured on the user's REAL Hindi clip

Clip: 63 s real Hindi physics lecture (Wheatstone bridge / व्हीटस्टोन सेतु, practical-exam
prep, loud and slightly clipped, RMS -16.5 dB). No reference transcript exists, so
before/after is judged by readability and technical-term correctness, marked as such.

| Chain | Result on the real clip |
| --- | --- |
| A. Whisper small + prompt, plain | COLLAPSED into a repetition loop ("अप अप अप..." for 40+ s). Unusable. |
| B. A + preprocess (highpass+afftdn+loudnorm) + chunking | Still looped ("अभिक्रिप्थ..." x20, "तो तो तो..."). Unusable. |
| C. A + repetition_penalty=1.15, no_repeat_ngram_size=3, condition_on_previous_text=False | LOOPS GONE. Fully readable lecture: Wheatstone bridge, 4 resistors, galvanometer, P/Q=R/S, no current, 4 bulbs. Technical terms recoverable. |
| D. C + glossary post-correction (22 fixes) | व्हीटस्टोन, सेतु, प्रतिरोध, गैल्वेनोमीटर, करंट, बल्ब, अनुपात, प्रैक्टिकल, एग्ज़ाम, क्लास all correct; foreign-script glyphs (Tamil/Bengali whisper noise) stripped. SHIPPED. |

- repetition_penalty + no_repeat_ngram_size was THE fix for real-audio loops. Measured, not guessed.
- Preprocessing (afftdn+loudnorm) made things equal or worse on this loud clip and on clean
  FLEURS speech (WER 0.433 -> 0.500 on clip 0 with prompt in both). It now defaults OFF
  (VAA_PREPROCESS=1 enables it for genuinely noisy recordings). Honest negative result.
- On clean FLEURS read speech the Hindi technical prompt helped slightly (0.467 -> 0.433).
- Post-correction is an explicit FIX_MAP of garbles actually observed on real audio + fuzzy
  matching that only moves tokens TOWARD glossary terms. One over-correction was caught and
  fixed (बल्बो is a valid plural and is now protected).
- Remaining known-wrong fragments in the shipped real-clip transcript (listed honestly):
  परिबच्यों (likely तो बच्चों), मना (बना), किले (लिए), भीकल्फ (विकल्प), कुई (क्योंकि),
  लाईब (लाइव), जार (चार), पक्र्त्ोधों (प्रतिरोधों), भॉजाँ (भुजाओं), बराभा रहानी (बराबर रहें),
  समपल (सिंपल), याम (यहाँ), सेथू (सेतु), जल्या (जला), मतलः (मतलब), भिच (बीच),
  फ्लों न रही हो राग (फ्लो नहीं हो रहा), खालो कर लीजे (खाली कर लीजिए), परस्ना (प्रश्न),
  नेक्स (next), जोया बतादुंगा (ज़रूर बता दूँगा), से तू (सेतु, split token).
  These are exactly what the Gemini key path (or a Hindi fine-tuned model on a bigger box)
  would clean up; the glossary covers the high-frequency technical vocabulary.
- Tamil output on the corrected real transcript (MyMemory, REAL): physics is right -
  "வீட்ஸ்டோன் பிரிட்ஜ்", "நான்கு மின்தடைகள்", "P/Q = R/S", "கால்வனோமீட்டரில் எந்த
  மின்னோட்டமும் பாய்வதில்லை". Screenshot mozhi_4_real_clip_tamil.png verified visually,
  1:20 Tamil audio plays.
- UNTESTED: Gemini key path (needs his free key), collabora faster-whisper-large-v2-hindi
  (needs ~4 GB RAM server), whisper medium local (fits RAM but ~4x slower than small; not run
  within build-box time limits).

## 7. No-key explanation quality round (measured on the real clip)

Chain is now: glossary-fixed Hindi transcript -> tutor step -> TTS.

Tutor step before/after on the real 63 s Wheatstone clip:

- BEFORE: MyMemory/Google direct translation. Literally translated the ASR garble along with
  the good text; output was choppy and carried errors into Tamil (e.g. the चै/छह-style number
  confusion risk, awkward word salad around garbled fragments).
- AFTER: no-key LLM tutor via pollinations.ai anonymous tier (OpenAI-compatible endpoint;
  observed backing models gpt-oss-20b / gpt-6-luna-classic). Prompt: simple Tamil for a
  class-10 student, 6-9 short sentences, formulas and technical terms in English brackets,
  ratios kept exactly, silently correct ASR errors from context, no new topics.
  MEASURED on all four languages: P/Q = R/S kept exactly in ta/ml/te/kn; (Wheatstone bridge)
  and (galvanometer) bracketed; physics correct (4 resistors, balanced ratio, no galvanometer
  current, middle bulb off). Screenshot mozhi_5_tutor_tamil.png verified visually.
- Reliability, honestly: the anonymous tier returned HTTP 402 (quota) intermittently during
  the build - 3 retries with 12 s backoff are coded; if all fail the app falls back to
  Google/MyMemory translation and the badge says which engine answered. Tamil cache was built
  from a real LLM response captured minutes earlier (same transcript, same prompt) because
  the quota hit exactly on the Tamil re-run. The shipped meta marks the engine.
- Privacy: this path sends the transcript to pollinations.ai. The engine badge says so, and
  VAA_NO_LLM=1 disables it (falls back to plain translation). With his free Gemini key none
  of this is used - Gemini Flash does the tutor step instead.
- Still weak: (1) LLM tutor quality for Malayalam/Kannada script is good but less verified
  than Tamil (I can read Tamil better); (2) pollinations quota is outside our control -
  demo day should use the Gemini key or pre-warmed cache; (3) the transcript's residual
  garbles (section 6 list) are the ceiling for any translation step.

## Voice-first update (Round 2 brief: main task done by speaking)
- Browser mic recording (MediaRecorder -> webm/ogg/m4a) posts to /api/explain; ffmpeg decodes all three.
- /api/doubt: doubt audio -> local whisper (auto language detect) -> LLM answer with lecture
  transcript as context -> edge-tts. Doubt ASR quality on ta/ml/te/kn with whisper-small is weaker
  than Hindi; Hindi/English doubts are the reliable path (marked in README).
- Tested headless with Chrome fake mic fed a real Hindi wav: record -> auto-run -> result;
  spoken doubt -> transcribed, answered, spoken. Engine badges shown on doubt cards.
- Single pipeline lock: concurrent ASR OOM-kills 2 GB hosts; /api/explain and /api/doubt serialize.
