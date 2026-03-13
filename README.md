# Voice-to-Text Pipeline

A modular pipeline for converting speech to text using OpenAI Whisper. Built for learning and experimentation with audio processing concepts.

## Project Structure

```
voice-to-text/
├── input/                  # Raw audio files go here
│   └── test_audio.wav
├── modules/
│   ├── audio_capture.py    # Module 1: ADC (load/record audio)
│   ├── feature_extraction.py # Module 2: Spectrogram
│   └── transcriber.py      # Modules 3–5: Whisper transcription
├── output/
│   └── transcriptions/     # Transcribed text saved here
├── notebooks/
│   └── exploration.ipynb  # Experiments & learning
├── main.py                 # Runs the full pipeline
├── requirements.txt
└── README.md
```

## Modules

| Module | File | Purpose |
|--------|------|---------|
| 1 | `audio_capture.py` | Load audio from files, record from mic. ADC concepts: sample rate, bit depth, channels. |
| 2 | `feature_extraction.py` | Compute mel spectrogram from raw audio. |
| 3–5 | `transcriber.py` | Load Whisper model, encode/decode audio, post-process with timestamps. |

## Setup

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Note:** PyAudio may need system libraries. On macOS: `brew install portaudio`. On Ubuntu: `sudo apt install portaudio19-dev`.

## Usage

### Transcribe an audio file

```bash
# Default: transcribe input/test_audio.wav
python main.py

# Specify input file
python main.py input/my_recording.wav

# Use a smaller/faster model
python main.py -m tiny input/test_audio.wav

# Use a larger model for better accuracy
python main.py -m small input/test_audio.wav

# Force English
python main.py -l en input/test_audio.wav
```

### Output

Transcriptions are saved to `output/transcriptions/<filename>.txt` with optional timestamps.

## Programmatic Usage

```python
from modules import load_audio, transcribe, save_transcription

# Load and transcribe
audio, sr = load_audio("input/test_audio.wav")
result = transcribe(audio_path="input/test_audio.wav", model_name="base")
save_transcription(result, "output/transcriptions/out.txt")
print(result["text"])
```

## Recording from Microphone

```python
from modules.audio_capture import record_audio, save_audio

audio, sr = record_audio(duration_sec=5)
save_audio("input/my_recording.wav", audio, sr)
```

## Notebooks

Use `notebooks/exploration.ipynb` to experiment with audio loading, spectrograms, and model behavior.

## License

MIT
