"""
Voice-to-Text Web Application
Browser captures microphone audio → streams Float32 PCM via Socket.IO →
Flask accumulates in RAM → Whisper transcribes on stop → segments emitted back.

Threading model:
  Main thread     — Flask/Socket.IO (async_mode='threading')
  whisper_thread  — loads model once, transcribes full recordings
  listener_thread — reads results queue, emits segments to browser
"""

import queue
import numpy as np
import scipy.signal
from datetime import datetime
from threading import Thread
from flask import Flask, request, send_from_directory
from flask_socketio import SocketIO
import whisper

SAMPLERATE = 16000   # Whisper's required input rate

app = Flask(__name__, static_folder="static")
app.config["SECRET_KEY"] = "voice-to-text"
socketio = SocketIO(
    app,
    async_mode="threading",
    cors_allowed_origins="*",
    ping_timeout=120,
    ping_interval=60,
)

# ---------------------------------------------------------------------------
# Shared queues
# ---------------------------------------------------------------------------
whisper_queue = queue.Queue()   # (audio: np.ndarray, orig_sr: int, sid: str)
results_queue = queue.Queue()   # {sid, segments, language} or {sid, error}

# In-memory session state (single user, local app)
state = {
    "recording": False,
    "buffer": [],        # list of np.ndarray float32 chunks
    "sample_rate": SAMPLERATE,
    "sid": None,
}


# ---------------------------------------------------------------------------
# Whisper worker thread
# ---------------------------------------------------------------------------
def whisper_worker():
    """Load Whisper once. Block on whisper_queue, transcribe, push to results_queue."""
    print("[Whisper] Loading model (base)...")
    model = whisper.load_model("base")
    print("[Whisper] Model ready.")

    while True:
        item = whisper_queue.get()   # blocking — zero CPU when idle

        if item is None:             # sentinel → shutdown
            print("[Whisper] Shutting down.")
            break

        audio, orig_sr, sid = item

        try:
            audio = np.array(audio, dtype=np.float32).flatten()

            # Resample to 16kHz if browser captured at a different rate
            if orig_sr != SAMPLERATE:
                n_out = int(len(audio) * SAMPLERATE / orig_sr)
                audio = scipy.signal.resample(audio, n_out).astype(np.float32)

            if len(audio) < SAMPLERATE:   # less than 1 second — skip
                results_queue.put({"sid": sid, "segments": [], "language": "unknown"})
                continue

            result = model.transcribe(
                audio,
                task="transcribe",                 # never translate — output = input language
                language=None,                     # auto-detect
                fp16=False,                        # CPU-safe
                condition_on_previous_text=False,
            )

            results_queue.put({
                "sid":      sid,
                "segments": result.get("segments", []),
                "language": result.get("language", "unknown"),
            })

        except Exception as e:
            print(f"[Whisper] Error: {e}")
            results_queue.put({"sid": sid, "error": str(e)})


# ---------------------------------------------------------------------------
# Results listener thread
# ---------------------------------------------------------------------------
def results_listener():
    """Block on results_queue, emit each segment then transcription_complete."""
    while True:
        try:
            result = results_queue.get()
            sid = result["sid"]
            now = datetime.now().strftime("%H:%M:%S")

            if "error" in result:
                socketio.emit("transcription", {
                    "error":     result["error"],
                    "timestamp": now,
                }, room=sid)
                socketio.emit("transcription_complete", room=sid)
                continue

            for seg in result["segments"]:
                text = seg["text"].strip()
                if text:
                    socketio.emit("transcription", {
                        "text":      text,
                        "language":  result["language"],
                        "timestamp": now,
                        "duration":  float(seg["end"] - seg["start"]),
                    }, room=sid)

            socketio.emit("transcription_complete", room=sid)

        except Exception:
            pass


# ---------------------------------------------------------------------------
# Socket.IO event handlers
# ---------------------------------------------------------------------------
@socketio.on("start_recording")
def handle_start(data=None):
    state["recording"] = True
    state["buffer"] = []
    state["sample_rate"] = int((data or {}).get("sampleRate", SAMPLERATE))
    state["sid"] = request.sid
    socketio.emit("recording_started", room=request.sid)


@socketio.on("audio_chunk")
def handle_audio_chunk(data):
    if not state["recording"]:
        return
    chunk = np.frombuffer(bytes(data), dtype=np.float32).copy()
    if len(chunk) > 0:
        state["buffer"].append(chunk)


@socketio.on("stop_recording")
def handle_stop():
    if not state["recording"]:
        return
    state["recording"] = False
    sid = request.sid
    socketio.emit("recording_stopped", room=sid)

    if state["buffer"]:
        audio = np.concatenate(state["buffer"])
        whisper_queue.put((audio, state["sample_rate"], sid))
    else:
        socketio.emit("transcription_complete", room=sid)


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    Thread(target=whisper_worker, daemon=True, name="WhisperWorker").start()
    Thread(target=results_listener, daemon=True, name="ResultsListener").start()

    print("[Flask] Serving at http://127.0.0.1:5000")
    socketio.run(app, host="127.0.0.1", port=5000, debug=False, allow_unsafe_werkzeug=True)
