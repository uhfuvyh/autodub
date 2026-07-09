import os
try:
    from simple_diarizer.diarizer import Diarizer as SimpleDiarizer
    HAS_DIARIZER = True
except Exception as e:
    print(f"Warning: Failed to load simple_diarizer ({e}). Using fallback diarizer.")
    HAS_DIARIZER = False
import torch
import librosa

class Diarizer:
    def __init__(self):
        # Using simple_diarizer which utilizes open SpeechBrain models 
        # instead of gated Pyannote models. No token required!
        print("Initializing token-free Offline Diarizer...")
        pass
        
    def diarize(self, audio_path):
        """
        Diarizes the audio to identify speakers and their timestamps.
        Returns a list of dictionaries with start, end, and speaker_id.
        """
        if not HAS_DIARIZER:
            print("Using fallback diarization (Single Speaker)...")
            duration = librosa.get_duration(path=audio_path)
            return [{"start": 0.0, "end": duration, "speaker": "Speaker_0"}]

        print(f"Loading Diarization model into VRAM...")
        # num_speakers=None lets the model guess the number of speakers
        diarizer = SimpleDiarizer(embed_model='xvec', cluster_method='sc')
        
        print(f"Diarizing {audio_path}...")
        # Perform diarization
        segments = diarizer.diarize(audio_path, num_speakers=None)
        
        results = []
        for segment in segments:
            results.append({
                "start": segment["start"],
                "end": segment["end"],
                "speaker": f"Speaker_{segment['label']}"
            })
            
        print("Unloading Diarization model from VRAM...")
        del diarizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return results
