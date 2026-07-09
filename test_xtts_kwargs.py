from TTS.api import TTS
import os
import torch
import torchaudio
import librosa

def safe_load(filepath, **kwargs):
    wav, sr = librosa.load(filepath, sr=None, mono=False)
    if wav.ndim == 1:
        wav = wav.reshape(1, -1)
    return torch.from_numpy(wav).float(), sr

torchaudio.load = safe_load

print("Loading model...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
print("Generating with speed=1.5...")
try:
    tts.tts_to_file(
        text="This is a test to see if speed parameter works.",
        speaker_wav="data/audio/test_video.wav",
        language="en",
        file_path="speed_test.wav",
        speed=1.5
    )
    print("SUCCESS")
except Exception as e:
    print(f"FAILED: {e}")
