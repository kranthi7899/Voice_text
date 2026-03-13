# Voice-to-Text Project

## What this is
Real-time voice-to-text web app. Records microphone audio in the browser, transcribes it server-side using OpenAI Whisper, and streams results back via WebSocket.

## Stack
- **Backend:** Python, Flask, Flask-SocketIO, eventlet
- **Transcription:** OpenAI Whisper (`base` model), runs locally
- **Audio capture:** `sounddevice` (server-side mic access)
- **Frontend:** Single HTML file with vanilla JS + Socket.IO client
- **Run:** `python app.py` → serves at http://127.0.0.1:5000

## File map
| File | Purpose |
|------|---------|
| `app.py` | Flask app + SocketIO events + audio pipeline |
| `static/index.html` | Full frontend (HTML + CSS + JS in one file) |
| `requirements.txt` | Python dependencies |
| `input/` | Audio files for testing (`.mp3`, `.wav`) |
| `output/transcriptions/` | Saved transcription text files |

## How it works
1. Browser connects via Socket.IO
2. User clicks Record → `start_recording` event → server opens `sounddevice.InputStream`
3. `audio_callback` fills `recording_buffer` with raw float32 PCM (16kHz, mono)
4. `recording_loop` greenlet checks every 1s — when 5s of audio accumulated, slices it and spawns a background greenlet to transcribe
5. Whisper transcribes the chunk → emits `transcription` event with `{text, language, timestamp, duration}`
6. Frontend renders chunks, keeping only last 10s of audio worth of text visible
7. Stop → processes remaining buffer (if ≥ 1s), closes stream

## Key constants (app.py)
- `SAMPLERATE = 16000` — Whisper expects 16kHz
- `CHUNK_DURATION_SEC = 5` — process audio in 5s chunks
- `MIN_PARTIAL_SEC = 1` — minimum audio to transcribe on stop
- Whisper model: `"base"` (loaded once at startup)

## Frontend notes (static/index.html)
- Language labels defined for: `en`, `hi`, `te` (English, Hindi, Telugu)
- `MAX_DISPLAY_DURATION = 10` seconds of chunks shown at a time
- No build step — plain HTML/CSS/JS
