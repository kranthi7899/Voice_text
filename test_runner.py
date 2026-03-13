#!/usr/bin/env python3
"""
Voice-to-Text Pipeline Test Runner
Tests transcription accuracy, speed, and language detection
using pre-recorded audio samples (no live microphone needed).
"""

import os
import sys
import time
import tempfile
import numpy as np
import soundfile as sf
import librosa
import whisper

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_NAME   = "small"       # matches app.py
SAMPLERATE   = 16000
MIN_SAMPLES  = SAMPLERATE    # at least 1 second of audio
TEST_DIR     = "test_audio"

# Expected language codes (Whisper's ISO 639-1)
LANG_EN = "en"
LANG_HI = "hi"
LANG_TE = "te"

# ── Audio helpers ──────────────────────────────────────────────────────────────
def load_audio(filepath: str) -> np.ndarray:
    """Load any audio file → 16kHz mono float32 numpy array."""
    audio, sr = librosa.load(filepath, sr=SAMPLERATE, mono=True)
    return audio.astype(np.float32)


def generate_tts(text: str, lang: str, out_path: str) -> bool:
    """Generate speech with gTTS and save as WAV. Returns True on success."""
    try:
        from gtts import gTTS
        import io
        tts = gTTS(text=text, lang=lang, slow=False)
        mp3_buf = io.BytesIO()
        tts.write_to_fp(mp3_buf)
        mp3_buf.seek(0)
        # Decode MP3 in memory with librosa
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(mp3_buf.read())
            tmp_path = tmp.name
        audio, _ = librosa.load(tmp_path, sr=SAMPLERATE, mono=True)
        os.unlink(tmp_path)
        sf.write(out_path, audio.astype(np.float32), SAMPLERATE)
        return True
    except Exception as e:
        print(f"  [WARN] gTTS failed for {out_path}: {e}")
        return False


# ── Test data ─────────────────────────────────────────────────────────────────
TEST_CASES = [
    {
        "id":           "short_en",
        "name":         "Short English (5-10s)",
        "path":         f"{TEST_DIR}/short_english.wav",
        "tts_text":     "The weather today is sunny and warm. I enjoy walking in the park every morning.",
        "tts_lang":     "en",
        "expected_lang": LANG_EN,
        "max_time_sec": 5.0,   # must finish within 5s (short clip, fast model)
    },
    {
        "id":           "long_en",
        "name":         "Long English (20-30s)",
        "path":         f"{TEST_DIR}/long_english.wav",
        "tts_text":     (
            "Artificial intelligence has transformed the way we live and work. "
            "From virtual assistants to self-driving cars, AI is becoming an integral part "
            "of our daily lives. Machine learning algorithms analyze vast amounts of data "
            "to make predictions and decisions. Natural language processing allows computers "
            "to understand and generate human text. The future of AI holds enormous potential "
            "for solving complex global challenges in healthcare, climate, and education."
        ),
        "tts_lang":     "en",
        "expected_lang": LANG_EN,
        "max_time_sec": None,  # no speed limit for long clips
    },
    {
        "id":           "hindi",
        "name":         "Hindi Speech",
        "path":         f"{TEST_DIR}/hindi_speech.wav",
        "tts_text":     "नमस्ते, मेरा नाम राज है। मैं भारत में रहता हूं। आज का मौसम बहुत अच्छा है। मुझे हिंदी बोलना पसंद है।",
        "tts_lang":     "hi",
        "expected_lang": LANG_HI,
        "max_time_sec": None,
    },
    {
        "id":           "telugu",
        "name":         "Telugu Speech",
        "path":         f"{TEST_DIR}/telugu_speech.wav",
        "tts_text":     "నమస్కారం, నా పేరు రాజు. నేను భారతదేశంలో నివసిస్తున్నాను. ఈ రోజు వాతావరణం చాలా బాగుంది.",
        "tts_lang":     "te",
        "expected_lang": LANG_TE,
        "max_time_sec": None,
    },
]

# Existing audio in input/ directory — tested without language expectation
EXTRA_INPUTS = [
    f"input/{f}" for f in os.listdir("input")
    if f.endswith((".mp3", ".wav")) and not f.startswith(".")
] if os.path.isdir("input") else []


# ── Core transcription (mirrors app.py's transcribe_chunk) ────────────────────
def transcribe(model, audio: np.ndarray) -> dict:
    result = model.transcribe(
        audio,
        task="transcribe",               # never translate
        language=None,                   # auto-detect
        fp16=False,
        condition_on_previous_text=False,
    )
    return result


# ── Single test runner ────────────────────────────────────────────────────────
def run_test(model, name: str, filepath: str,
             expected_lang: str | None = None,
             max_time_sec: float | None = None) -> dict:
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  TEST : {name}")
    print(f"  FILE : {filepath}")

    if not os.path.exists(filepath):
        print("  STATUS: SKIP — file not found")
        return {"name": name, "status": "SKIP", "reason": "not found"}

    # Load
    try:
        audio = load_audio(filepath)
    except Exception as e:
        print(f"  STATUS: FAIL — could not load: {e}")
        return {"name": name, "status": "FAIL", "issues": [f"load error: {e}"]}

    duration = len(audio) / SAMPLERATE
    print(f"  DURATION: {duration:.2f}s")

    if len(audio) < MIN_SAMPLES:
        print(f"  STATUS: SKIP — too short ({duration:.2f}s < 1s)")
        return {"name": name, "status": "SKIP", "reason": "too short"}

    # Transcribe
    t0 = time.perf_counter()
    result = transcribe(model, audio)
    elapsed = time.perf_counter() - t0

    text = (result.get("text") or "").strip()
    lang = result.get("language", "unknown")

    print(f"  TIME   : {elapsed:.2f}s")
    print(f"  LANG   : {lang}")
    print(f"  TEXT   : {text[:250]}{'…' if len(text) > 250 else ''}")

    # Evaluate
    issues = []
    if not text:
        issues.append("empty transcription")
    if max_time_sec and elapsed > max_time_sec:
        issues.append(f"too slow: {elapsed:.2f}s > {max_time_sec}s limit")
    if expected_lang and lang != expected_lang:
        issues.append(f"wrong language: got '{lang}', expected '{expected_lang}'")

    status = "PASS" if not issues else "FAIL"
    print(f"  STATUS : {status}" + (f" — {'; '.join(issues)}" if issues else ""))

    return {
        "name":              name,
        "status":            status,
        "duration_sec":      round(duration, 2),
        "transcription_sec": round(elapsed, 2),
        "detected_lang":     lang,
        "text":              text,
        "issues":            issues,
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> int:
    print("=" * 60)
    print("  Voice-to-Text Pipeline Test Runner")
    print("=" * 60)

    os.makedirs(TEST_DIR, exist_ok=True)

    # Generate synthetic test audio where files don't exist yet
    print("\nPreparing test audio samples …")
    for tc in TEST_CASES:
        if not os.path.exists(tc["path"]):
            print(f"  Generating: {tc['path']}")
            generate_tts(tc["tts_text"], tc["tts_lang"], tc["path"])
        else:
            print(f"  Exists    : {tc['path']}")

    # Load model once
    print(f"\nLoading Whisper model '{MODEL_NAME}' …")
    t0 = time.perf_counter()
    model = whisper.load_model(MODEL_NAME)
    print(f"Model ready in {time.perf_counter() - t0:.1f}s")

    # Run structured tests
    results = []
    for tc in TEST_CASES:
        r = run_test(model, tc["name"], tc["path"],
                     tc.get("expected_lang"), tc.get("max_time_sec"))
        results.append(r)

    # Run on existing input files (no language expectation)
    if EXTRA_INPUTS:
        print("\n  (Testing existing input/ files …)")
        for path in sorted(EXTRA_INPUTS):
            r = run_test(model, f"Existing: {os.path.basename(path)}", path)
            results.append(r)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)

    icon = {"PASS": "✓", "FAIL": "✗", "SKIP": "○"}
    for r in results:
        sym = icon.get(r["status"], "?")
        line = f"  {sym}  {r['name']}: {r['status']}"
        if r.get("transcription_sec"):
            line += f"  ({r['transcription_sec']}s)"
        if r.get("detected_lang"):
            line += f"  [{r['detected_lang']}]"
        print(line)
        for issue in r.get("issues", []):
            print(f"       → {issue}")

    passed  = sum(1 for r in results if r["status"] == "PASS")
    failed  = sum(1 for r in results if r["status"] == "FAIL")
    skipped = sum(1 for r in results if r["status"] == "SKIP")
    print(f"\n  {passed} passed  •  {failed} failed  •  {skipped} skipped")

    # ── Criteria checklist ────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  ACCEPTANCE CRITERIA")
    print("─" * 60)

    by_id = {tc["id"]: None for tc in TEST_CASES}
    for tc in TEST_CASES:
        for r in results:
            if r["name"] == tc["name"]:
                by_id[tc["id"]] = r

    def crit(label, passed_bool):
        s = "✓ PASS" if passed_bool else "✗ FAIL"
        print(f"  {s}  {label}")

    r_shen = by_id.get("short_en")
    r_lgen = by_id.get("long_en")
    r_hi   = by_id.get("hindi")
    r_te   = by_id.get("telugu")

    crit("English transcribed in < 5s",
         r_shen and r_shen["status"] == "PASS")
    crit("Long English fully transcribed",
         r_lgen and r_lgen["status"] == "PASS" and bool(r_lgen.get("text")))
    crit("Hindi → Hindi script (not English)",
         r_hi and r_hi.get("detected_lang") == LANG_HI)
    crit("Telugu → Telugu script (not English)",
         r_te and r_te.get("detected_lang") == LANG_TE)

    print()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
