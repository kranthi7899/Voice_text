import sounddevice as sd
import soundfile as sf
import numpy as np
import os
from datetime import datetime

def record_audio(samplerate=16000):
    """Record audio: press ENTER to start, press ENTER again to stop."""
    print("Press ENTER to start recording...")
    input()

    print("Recording... Press ENTER to stop.")
    recording = []

    def audio_callback(indata, frames, time, status):
        if status:
            print(status)
        recording.append(indata.copy())

    stream = sd.InputStream(
        samplerate=samplerate,
        channels=1,
        dtype='float32',
        callback=audio_callback,
        blocksize=1024,
    )
    stream.start()

    input()

    stream.stop()
    stream.close()

    if not recording:
        raise RuntimeError("No audio recorded")

    audio = np.concatenate(recording, axis=0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"input/recording_{timestamp}.wav"

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    sf.write(filename, audio, samplerate)

    print(f"Recording saved to {filename}")
    return filename
