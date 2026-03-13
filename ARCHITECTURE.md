# Voice-to-Text — Architecture & Change History

## Table of Contents
1. [What the Original Code Did](#1-what-the-original-code-did-v1)
2. [What Broke and Why](#2-what-broke-and-why)
3. [Failed Attempt — Multiprocessing with Sounddevice (V2)](#3-failed-attempt--multiprocessing-with-sounddevice-v2)
4. [What We Built — Final Architecture (V3)](#4-what-we-built--final-architecture-v3)
5. [Full Data Flow](#5-full-data-flow)
6. [File Reference](#6-file-reference)
7. [Socket.IO Event Contract](#7-socketio-event-contract)
8. [Key Design Decisions & Why](#8-key-design-decisions--why)

---

## 1. What the Original Code Did (V1)

### Architecture: Single process, eventlet greenlets

Everything ran in one Python process. `eventlet.monkey_patch()` replaced Python's standard threading and socket libraries with cooperative greenlets — lightweight "fake threads" that yield control to each other voluntarily.

```
Single Process (eventlet)
│
├── Flask HTTP server
├── Socket.IO event handlers (greenlets)
├── sounddevice.InputStream → audio_callback → recording_buffer (list)
├── recording_loop greenlet — checks buffer every 1s
└── process_and_emit greenlet — calls Whisper, emits result
```

### How it worked step by step

1. Browser connects via Socket.IO
2. User clicks Record → browser emits `start_recording`
3. Server opens `sounddevice.InputStream` with a callback that appends raw float32 PCM frames to `recording_buffer`
4. A `recording_loop` greenlet wakes every 1 second, checks if the buffer has accumulated 3 seconds of audio (48,000 samples at 16kHz), and if so, slices that chunk out and spawns a `process_and_emit` greenlet
5. `process_and_emit` calls `model.transcribe()` (Whisper), gets back text, emits `transcription` event to browser
6. Browser displays the text chunk
7. User clicks Stop → remaining buffer (if ≥ 1s) is transcribed, stream closed

### The core problem

Whisper runs CPU-bound PyTorch computation. It does not do any I/O. Because eventlet only works cooperatively — a greenlet must voluntarily yield — Whisper **never yields**. While Whisper is running, the entire event loop is frozen. No other Socket.IO events can be processed.

**Symptom:** Clicking Stop while Whisper is transcribing freezes the browser. The `recording_stopped` event cannot be emitted until Whisper finishes (sometimes 3–8 seconds later). The button stays stuck.

### Original constants

| Constant | Value | Purpose |
|---|---|---|
| `SAMPLERATE` | 16000 | Whisper's required input rate |
| `CHUNK_DURATION_SEC` | 3 | Accumulate 3s then transcribe |
| `SAMPLES_PER_CHUNK` | 48000 | 16000 × 3 |
| `MIN_PARTIAL_SEC` | 1 | Minimum audio to transcribe on stop |

### Original key functions

| Function | Role |
|---|---|
| `load_model()` | Load Whisper `small` at startup |
| `audio_callback()` | sounddevice callback — appends PCM to buffer |
| `recording_loop()` | Greenlet — slices 3s chunks, triggers transcription |
| `process_and_emit()` | Greenlet — calls Whisper, emits `transcription` |
| `handle_start()` | Socket.IO: opens stream, starts loop |
| `handle_stop()` | Socket.IO: closes stream, flushes remainder |

---

## 2. What Broke and Why

### Problem 1: Whisper blocks Socket.IO (original v1 issue)

As described above — CPU-bound Whisper computation never yields to the eventlet hub, freezing all Socket.IO event handling during transcription.

### Problem 2: Transcription never appeared (emerged in V2)

After moving to multiprocessing, the symptom was: browser shows "Transcribing..." indefinitely but no transcription text ever appeared.

**Root cause:** On macOS, the operating system grants microphone permission only to the **main process** — the process that was launched and registered with the OS. When Python's `multiprocessing` spawns a child process using the `spawn` start method (the macOS default since Python 3.8), that child process is a completely fresh Python interpreter. It inherits nothing from the parent, including OS-level microphone permission.

`sounddevice.InputStream` in the child process would either fail silently or open a stream that produced zero audio — no error was raised, it simply captured nothing. The result: the Whisper worker received empty or missing data, produced no output, `results_queue` stayed empty, `poll_results` never emitted anything, and the browser waited forever.

### Problem 3: Eventlet deprecation and "invalid session" errors

Eventlet has been placed in maintenance-only mode by its maintainers. In recent versions it causes instability with Flask-SocketIO — specifically, session IDs become invalid mid-connection, causing the browser to repeatedly reconnect and lose state. This manifested as the Socket.IO connection dropping intermittently.

---

## 3. Failed Attempt — Multiprocessing with Sounddevice (V2)

This intermediate version was built to fix Problem 1 (Whisper blocking Socket.IO) but introduced Problem 2 (macOS mic permission).

### Architecture attempted

```
Process 1: Flask/SocketIO (main)
    │  audio_control_queue (start/stop signals)
    ▼
Process 2: Audio Capture (sounddevice) ← FAILED HERE
    │  whisper_queue (numpy float32 arrays)
    ▼
Process 3: Whisper Worker
    │  results_queue (segment dicts)
    ▼
Process 1: poll_results greenlet → socketio.emit("transcription")
```

### What was correct about this design

- Separating Whisper into its own process was the right call — it prevents blocking
- The queue-based IPC pattern was correct
- The `poll_results` greenlet with `get_nowait()` was the right way to bridge multiprocessing.Queue with eventlet/gevent

### What was fatally wrong

Process 2 used `sounddevice.InputStream` to capture the microphone. On macOS, the OS does not propagate mic permission to spawned child processes. Process 2 had no audio. Nothing ever reached Whisper. The entire pipeline was silently dead from step 2.

### Why it wasn't caught immediately

`sounddevice.InputStream.start()` does not raise an exception when it can't access the mic in a subprocess — it opens a stream that simply produces silence or never fires the callback. There was no error to catch.

---

## 4. What We Built — Final Architecture (V3)

### The insight

The browser already has microphone permission — the user grants it explicitly via the browser's native permission dialog. Instead of trying to capture audio server-side (where subprocess mic permission is denied), let the browser capture audio and stream it to the server over the existing Socket.IO connection.

This removes the need for a server-side audio capture process entirely.

### Architecture overview

```
BROWSER (index.html)
├── getUserMedia() → mic permission granted
├── AudioContext + AnalyserNode → waveform visualisation
├── ScriptProcessorNode → captures raw Float32 PCM
│   └── socket.emit('audio_chunk', float32ArrayBuffer)  ← binary over WebSocket
│
│   [while recording: server accumulates chunks in RAM]
│
└── socket.emit('stop_recording')
        │
        ▼
MAIN PROCESS (Flask/SocketIO + gevent)
├── handle_audio_chunk() → state["buffer"].append(chunk)
├── handle_stop() → np.concatenate(buffer) → whisper_queue.put((audio, sampleRate))
│                 → emit "recording_stopped" immediately
│
├── poll_results() greenlet → reads results_queue → emit "transcription" per segment
│                           → emit "transcription_complete" when done
│
└── whisper_queue ─────────────────────────────────────────────────────────────┐
                                                                               │
WHISPER WORKER PROCESS                                                         │
├── whisper_queue.get()  ←─────────────────────────────────────────────────────┘
├── scipy.signal.resample() if orig_sr ≠ 16000
├── model.transcribe(audio, task="transcribe", language=None, fp16=False)
├── result["segments"] → results_queue.put({type:"segment", text, language, ...})
└── results_queue.put({type:"done"})
```

### Process breakdown

#### Main process — Flask/SocketIO

Runs `run_flask_server()`. The first thing this function does is call `gevent.monkey.patch_all()` which replaces Python's stdlib networking and threading with gevent's cooperative equivalents. Flask-SocketIO then uses gevent as its async backend.

Responsibilities:
- Serve `index.html` at `/`
- Handle all Socket.IO events from the browser
- Maintain the in-memory audio buffer (`state["buffer"]`)
- Send completed recordings to the Whisper worker via `whisper_queue`
- Run `poll_results()` as a background gevent greenlet that drains `results_queue` and emits segments to the browser

The main process never touches Whisper or the microphone. It only does I/O (network, queues) — which is exactly what gevent cooperative threading is designed for.

#### Whisper worker process — `whisper_worker()`

Spawned once at startup. Blocks on `whisper_queue.get()` (zero CPU usage when idle). When audio arrives:
1. Resamples to 16kHz if needed
2. Calls `model.transcribe()`
3. Iterates over `result["segments"]` and puts each into `results_queue`
4. Puts `{type: "done"}` to signal completion

Whisper can take 2–10 seconds per transcription on CPU. Because it runs in a completely separate OS process, this never blocks the Flask server. Socket.IO events continue flowing normally while Whisper works.

The model is loaded inside the worker function body (not at module top-level), so it only loads in this process — not in the main process.

### Why gevent instead of eventlet

Both are cooperative async libraries for Python. Eventlet is now in maintenance-only mode — its maintainers explicitly recommend against using it for new projects. Recent versions cause instability with Flask-SocketIO including invalid session errors and dropped connections.

Gevent is actively maintained, has the same API shape (monkey-patching, greenlets, sleep), and is the recommended async backend for Flask-SocketIO going forward. The migration was three line changes:

```python
# Before
import eventlet
eventlet.monkey_patch()
socketio = SocketIO(app, async_mode="eventlet", ...)
eventlet.sleep(0.05)

# After
from gevent import monkey
monkey.patch_all()
socketio = SocketIO(app, async_mode="gevent", ...)
gevent.sleep(0.05)
```

### Why gevent/eventlet imports are inside `run_flask_server()`

`multiprocessing` on macOS uses the `spawn` start method. When a child process is spawned, Python re-imports the entire `app.py` module from scratch in the child. If `monkey.patch_all()` were at the top level, it would run in every spawned child process too — including the Whisper worker.

Monkey-patching replaces `time.sleep`, `threading`, socket operations, etc. with cooperative gevent equivalents. Inside the Whisper worker, which is a real OS process doing CPU-bound work, this would break things unpredictably. Keeping the patch inside `run_flask_server()` means only the main process is patched.

### Why `multiprocessing.set_start_method("spawn")` is explicit

macOS Python 3.8+ defaults to `spawn` anyway, but being explicit documents the intent and prevents breakage if this code is ever run on Linux (which defaults to `fork`). `fork` + gevent is dangerous because forking a process that has already monkey-patched creates copies of gevent's internal state in the child, leading to deadlocks.

---

## 5. Full Data Flow

### Recording phase (user clicks Record)

```
1. User clicks Record button
2. Browser: chunks = [] (clear previous transcription)
3. Browser: await setupCapture()
   - navigator.mediaDevices.getUserMedia({ audio: true })
   - new AudioContext()  [sampleRate = browser native, typically 44100 or 48000]
   - createAnalyserNode → drawBars() animation loop starts
   - createScriptProcessorNode(4096, 1, 1)
     - bufferSize=4096 samples ≈ 93ms at 44100Hz
     - onaudioprocess fires every 93ms
     - each callback: socket.emit('audio_chunk', Float32Array.buffer)
   - isCapturing = true
4. Browser: socket.emit('start_recording', { sampleRate: 44100 })

5. Server handle_start():
   - state["recording"] = True
   - state["buffer"] = []
   - state["sample_rate"] = 44100
   - socketio.emit("recording_started")

6. Browser recording_started handler:
   - recordBtn.textContent = "Stop"
   - statusDot → red pulsing
   - statusText → "Recording..."

7. [Audio flows continuously]
   Browser ScriptProcessorNode → socket.emit('audio_chunk', binary)
   Server handle_audio_chunk():
   - np.frombuffer(bytes(data), dtype=np.float32).copy()
   - state["buffer"].append(chunk)
   [Repeats every ~93ms until stop]
```

### Stop and transcribe phase (user clicks Stop)

```
8. User clicks Stop button
9. Browser: teardownCapture()
   - isCapturing = false  (stops sending audio_chunk events)
   - captureProcessor.disconnect()
   - captureSource.disconnect()
   - cancelAnimationFrame() (waveform stops)
   - micStream.getTracks().forEach(t => t.stop())
   - audioCtx.close()
10. Browser: socket.emit('stop_recording')

11. Server handle_stop():
    - state["recording"] = False
    - socketio.emit("recording_stopped")   ← IMMEDIATE, no waiting for Whisper
    - audio = np.concatenate(state["buffer"])
      [e.g. 30s at 44100Hz = ~1.3M float32 samples = ~5MB]
    - whisper_queue.put((audio, 44100))

12. Browser recording_stopped handler:
    - recordBtn → "Record"
    - statusDot → purple pulsing
    - statusText → "Transcribing..."

13. [Main process continues handling events normally]
    poll_results() greenlet is looping every 50ms checking results_queue

14. Whisper worker (separate OS process):
    - whisper_queue.get() returns (audio, 44100)
    - scipy.signal.resample(audio, n_out=30*16000) → 480,000 samples at 16kHz
    - model.transcribe(audio_16k, task="transcribe", language=None, fp16=False,
                       condition_on_previous_text=False)
    - Whisper returns result["segments"] e.g.:
      [
        {start:0.0,  end:3.2,  text:" Hello, this is a test recording."},
        {start:3.2,  end:7.8,  text:" I am speaking in English today."},
        {start:7.8,  end:11.4, text:" The system should transcribe this accurately."},
      ]
    - For each segment:
      results_queue.put({type:"segment", text:"...", language:"en",
                         timestamp:"14:32:05", duration:3.2})
    - results_queue.put({type:"done"})

15. poll_results() greenlet (main process, every 50ms):
    - results_queue.get_nowait() → {type:"segment", ...}
    - socketio.emit("transcription", {text, language, timestamp, duration})
    - [loops, gets next segment]
    - socketio.emit("transcription", {text, language, timestamp, duration})
    - [loops, gets done]
    - socketio.emit("transcription_complete")

16. Browser:
    - Each "transcription" event → addChunk(data) → render()
      Displays a card with language badge, timestamp, text
    - "transcription_complete" event:
      statusDot → grey (idle)
      statusText → "Ready"
```

---

## 6. File Reference

### `app.py`

| Section | What it does |
|---|---|
| Top-level imports | Only stdlib + numpy — safe for all processes to import |
| `SAMPLERATE = 16000` | Whisper's required input rate |
| `whisper_worker()` | Process 2 entry point — loads model, transcribes, returns segments |
| `run_flask_server()` | Main process — gevent patch, Flask, Socket.IO, all event handlers |
| `state` dict | In-memory per-session: recording flag, audio buffer, sample rate |
| `poll_results()` | Gevent greenlet — bridges multiprocessing.Queue to Socket.IO emit |
| `handle_start()` | Socket.IO: initialises state, emits recording_started |
| `handle_audio_chunk()` | Socket.IO: receives binary PCM, appends to buffer |
| `handle_stop()` | Socket.IO: emits recording_stopped immediately, sends audio to Whisper |
| `if __name__ == "__main__"` | Spawn Whisper process, run Flask in main process, clean shutdown |

### `static/index.html`

Single file — all HTML, CSS, and JavaScript together. No build step.

| Section | What it does |
|---|---|
| CSS | Midnight purple dark theme. All layout and animation. Never changed. |
| Waveform bars setup | Creates 28 `<div>` bar elements for frequency visualisation |
| `setupCapture()` | Async — requests mic, creates AudioContext, AnalyserNode for waveform, ScriptProcessorNode for PCM streaming |
| `teardownCapture()` | Disconnects all Web Audio nodes, stops mic tracks, closes AudioContext |
| `drawBars()` | RAF loop — reads AnalyserNode frequency data, animates bar heights |
| `state` variables | `isRecording`, `isTransitioning`, `chunks`, `isCapturing` |
| `setTransitioning()` | Disables button during server round-trips; 5s safety valve to re-enable |
| `addChunk()` | Appends a transcription segment to `chunks` array, calls render() |
| `render()` | Rebuilds transcription list DOM from `chunks` array |
| `escapeHtml()` | XSS protection — uses textContent to safely encode text |
| Socket.IO handlers | `recording_started`, `recording_stopped`, `transcription`, `transcription_complete`, `disconnect` |
| Record button click | Async handler — `setupCapture()` then emit, or teardown then emit |

### `modules/` directory

Legacy modules from before the web app. Not used by `app.py`.

| File | Original purpose |
|---|---|
| `modules/transcribe.py` | CLI transcription from audio file, saves to `output/transcriptions/` |
| `modules/audio_capture.py` | CLI mic recorder using ENTER key to start/stop, saves WAV to `input/` |

---

## 7. Socket.IO Event Contract

### Browser → Server

| Event | Payload | When |
|---|---|---|
| `start_recording` | `{ sampleRate: number }` | User clicks Record (after mic setup) |
| `audio_chunk` | Binary `ArrayBuffer` (Float32 PCM) | Every ~93ms while recording |
| `stop_recording` | _(none)_ | User clicks Stop (after mic teardown) |

### Server → Browser

| Event | Payload | When |
|---|---|---|
| `recording_started` | _(none)_ | Server confirms recording has begun |
| `recording_stopped` | _(none)_ | Server confirms recording has stopped (immediate) |
| `transcription` | `{ text, language, timestamp, duration }` | One event per Whisper segment |
| `transcription_complete` | _(none)_ | All segments sent, Whisper is done |

### `transcription` payload fields

| Field | Type | Example | Notes |
|---|---|---|---|
| `text` | string | `" Hello world"` | Whisper segment text, stripped |
| `language` | string | `"en"`, `"hi"`, `"te"` | Auto-detected by Whisper |
| `timestamp` | string | `"14:32:05"` | Server clock time of transcription |
| `duration` | float | `3.2` | Length of this segment in seconds |

---

## 8. Key Design Decisions & Why

### Record fully, then transcribe — not simultaneous

The original code transcribed while recording (chunks sent to Whisper in real time). This required complex chunking logic (silence detection, hard cuts) and produced fragmented output — Whisper would sometimes split mid-sentence or hallucinate at chunk boundaries.

Transcribing the complete recording at once lets Whisper see the full audio context. Its output is more accurate, sentence boundaries are natural, and `condition_on_previous_text=False` is still used to keep each segment independent (prevents one bad segment from corrupting the next).

### Browser captures audio — not the server

macOS subprocess mic permission is non-negotiable. The browser already has permission via the OS dialog. This also means the server has no OS-level audio dependency at all — it's just a web server receiving bytes over a WebSocket.

### ScriptProcessorNode for PCM streaming

`ScriptProcessorNode` is technically deprecated in favour of `AudioWorklet`, but:
- AudioWorklet requires a separate worker JS file and more setup
- ScriptProcessorNode works in all browsers for a localhost app
- For a local tool with one user, the main-thread audio processing overhead is irrelevant

The node captures 4096 samples per callback (~93ms at 44100Hz), copies the Float32 channel data, and emits it as a binary ArrayBuffer over Socket.IO.

### Server-side resampling with scipy

The browser's `AudioContext` runs at the device's native sample rate — typically 44100Hz or 48000Hz on macOS. Whisper requires 16kHz input. Rather than trying to force `AudioContext({ sampleRate: 16000 })` (a hint browsers may ignore), the server receives audio at whatever rate the browser reports, and resamples using `scipy.signal.resample()` before passing to Whisper.

This makes the browser-side code simpler and more reliable across different hardware.

### `condition_on_previous_text=False`

Whisper has a mode where each segment uses the previous segment's text as a prompt, which can improve coherence but also allows errors to propagate. Setting this to `False` makes every segment independently transcribed — a bad segment (e.g. from a cough or noise burst) doesn't corrupt the next one.

### `task="transcribe"`, `language=None`

`task="transcribe"` means Whisper outputs text in the same language as the input. `language=None` means Whisper auto-detects the language. Together these ensure Telugu input → Telugu output, Hindi input → Hindi output, English input → English output. Setting `task="translate"` would force everything to English, which is explicitly not what this app does.

### `fp16=False`

Whisper can use 16-bit floating point arithmetic on CUDA GPUs for speed. On CPU (which this app uses), fp16 either silently falls back to fp32 or produces incorrect results. Setting `fp16=False` is explicit and safe.

### Daemon processes

Both spawned processes (`p_whisper`) are marked `daemon=True`. Daemon processes are automatically killed when the main process exits — including on crashes. Without this, a crash in the Flask server would leave Whisper running indefinitely in the background, holding the microphone or model in memory.

### `multiprocessing.Queue` + `get_nowait()` with gevent

`multiprocessing.Queue` uses OS-level pipes and semaphores. Gevent patches Python's `select` and socket operations, but `multiprocessing.Queue.get_nowait()` is a non-blocking check — it returns immediately if the queue is empty (raising `queue.Empty`) or immediately with data if available. This brief, non-blocking call is safe inside a gevent greenlet. The `except Exception: pass` catches the normal empty-queue case, and `gevent.sleep(0.05)` yields to the hub for 50ms between polls.

### Why `import gevent` is inside `poll_results()`

`gevent` itself is imported at the top of `run_flask_server()` via `from gevent import monkey`. For `gevent.sleep()`, the `import gevent` inside the function body re-uses the already-loaded module (Python caches imports) — it's not re-importing. This was a minor code structure choice; it could equivalently be `from gevent import sleep` at the function top.
