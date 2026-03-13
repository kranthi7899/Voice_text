import whisper
import os

_model = None

def get_model(name="small"):
    """Load model once and reuse."""
    global _model
    if _model is None:
        print(f"Loading Whisper model ({name})...")
        _model = whisper.load_model(name)
        print("Model loaded.")
    return _model


def transcribe_audio(filename="input/joeexample.wav"):
    model = get_model()

    print(f"Transcribing {filename}...")
    result = model.transcribe(
        filename,
        task="transcribe",      # never translate — preserve source language
        language=None,          # auto-detect: Telugu→Telugu, Hindi→Hindi
        fp16=False,
        condition_on_previous_text=False,
    )

    os.makedirs("output/transcriptions", exist_ok=True)
    output_file = "output/transcriptions/transcription.txt"

    with open(output_file, "w") as f:
        f.write(result["text"])

    print(f"Transcription saved to {output_file}")
    return result["text"]
