import mediapipe as mp
import sounddevice as sd
import numpy as np
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import audio
from mediapipe.tasks.python.components import containers
# import librosa  # No longer needed for real-time resampling

# Configuration
FS = 16000  # OPTIMIZATION: Capture audio at the model's required sample rate.
BLOCKSIZE = int(FS * 0.975)  # Approx 0.975s chunks for YAMNet context.
DEVICE_INDEX = 1  # Replace with your mic's device index (check with sd.query_devices())
MODEL_PATH = 'lite-model_yamnet_classification_tflite_1.tflite'  # Ensure this file exists in current dir
MAX_RESULTS = 5
SCORE_THRESHOLD = 0.5

# Define the classes you want to detect
CATEGORY_ALLOWLIST = [
    "Doorbell",
    "Smoke detector, smoke alarm",
    "Fire alarm",
    "Telephone bell ringing",
    "Water tap, faucet",
    "Baby cry, infant cry"
]

# Callback for printing classification results
def print_result(result: audio.AudioClassifierResult, timestamp_ms: int):
    if result and result.classifications:
        categories = result.classifications[0].categories
        if categories:
            print(f"\n--- Classifications at {timestamp_ms} ms ---")
            for category in categories:
                print(f"  - {category.category_name}: {category.score:.4f}")
        else:
            print(f"No significant classifications at {timestamp_ms} ms.")
    else:
        print(f"No results at {timestamp_ms} ms.")

# Set up AudioClassifier in stream mode
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = audio.AudioClassifierOptions(
    base_options=base_options,
    max_results=MAX_RESULTS,
    score_threshold=SCORE_THRESHOLD,
    running_mode=audio.RunningMode.AUDIO_STREAM,
    result_callback=print_result,
    category_allowlist=CATEGORY_ALLOWLIST  # Add the allowlist here
)

classifier = audio.AudioClassifier.create_from_options(options)

# Global timestamp tracker
current_timestamp_ms = 0

# Sounddevice callback to process audio chunks
def audio_callback(indata, frames, time_info, status):
    global current_timestamp_ms
    if status:
        print(f"Status: {status}")
        return
    
    # OPTIMIZATION: Audio is now captured at 16kHz, so no resampling is needed.
    # The audio data from the microphone can be used directly.
    audio_chunk = indata.flatten()
    
    audio_data = containers.AudioData(
        buffer_length=len(audio_chunk),
        audio_format=containers.AudioDataFormat(
            num_channels=1,
            sample_rate=FS  # The sample rate is now correctly set to 16000
        )
    )
    audio_data.load_from_array(audio_chunk)
    
    # Classify asynchronously
    classifier.classify_async(audio_data, current_timestamp_ms)

    # Increment timestamp based on the block duration
    current_timestamp_ms += int((frames / FS) * 1000)

print("Starting real-time audio classification. Speak or make sounds near the mic.")
print(f"Using device: {sd.query_devices(DEVICE_INDEX, 'input')['name']}")
print("Press Ctrl+C to stop.")

try:
    with sd.InputStream(samplerate=FS, channels=1, dtype='float32', 
                        device=DEVICE_INDEX, blocksize=BLOCKSIZE, 
                        callback=audio_callback):
        print("Stream started. Listening...")
        while True:
            time.sleep(0.1)  # Keep the main thread alive; callback handles audio
except KeyboardInterrupt:
    print("\nStopping classification.")
except Exception as e:
    print(f"Error: {e}")
finally:
    classifier.close()  # Clean up
    print("Done.")