from modules.audio_capture import record_audio
from modules.transcribe import transcribe_audio

# Step 1: Record live audio (ENTER to start, ENTER to stop)
audio_file = record_audio()

# Step 2: Transcribe it
text = transcribe_audio(audio_file)

# Step 3: Print transcription to console
print(text)
