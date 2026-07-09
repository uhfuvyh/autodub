import os
from transformers import AutoProcessor, AutoModel
from pyannote.audio import Pipeline
from dotenv import load_dotenv
import subprocess

def download_all():
    print("=== Model Downloader ===")
    print("Note: Faster-Whisper, Bark, and Pyannote will use their cached versions if already downloaded.")
    
    print("\n1. Verifying/Downloading Suno Bark (Small)...")
    try:
        AutoProcessor.from_pretrained("suno/bark-small")
        AutoModel.from_pretrained("suno/bark-small")
        print("Bark downloaded/cached successfully!")
    except Exception as e:
        print(f"Error downloading Bark: {e}")

    print("\n2. Verifying/Downloading Pyannote (Diarization)...")
    load_dotenv()
    hf_token = os.getenv("HUGGINGFACE_ACCESS_TOKEN")
    if hf_token and hf_token != "your_huggingface_token_here":
        try:
            Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
            print("Pyannote downloaded/cached successfully!")
        except Exception as e:
            print(f"Error downloading Pyannote: {e}")
            print("Make sure you accepted the user conditions on HuggingFace!")
    else:
        print("Skipping Pyannote: Please add your HUGGINGFACE_ACCESS_TOKEN to the .env file first.")

    print("\n3. Verifying/Downloading Demucs...")
    try:
        # Running demucs on a non-existent file will trigger the model download before failing on the file
        subprocess.run(["demucs", "-n", "htdemucs", "-d", "cpu", "dummy_file_trigger.wav"], capture_output=True)
        print("Demucs downloaded/cached successfully!")
    except Exception as e:
        print(f"Error triggering Demucs download: {e}")
        
    print("\nAll model download checks complete!")

if __name__ == "__main__":
    download_all()
