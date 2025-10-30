import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np

# --- Configuration (Based on arecord -l output) ---
FS = 48000  # Sample rate (Hz)
DURATION = 5  # Seconds
DEVICE_INDEX = 1 # Replace '1' with your mic's Card Number

# Record the audio
print("Recording...")
recording = sd.rec(int(DURATION * FS), samplerate=FS, channels=1, dtype='int16', device=DEVICE_INDEX)
sd.wait() # Wait until recording is finished

# Save the array to a WAV file
write('python_recording.wav', FS, recording)
print("Recording saved as python_recording.wav")





