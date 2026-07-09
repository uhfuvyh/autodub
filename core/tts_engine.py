import os
import torch
import soundfile as sf
import torchaudio

# --- MONKEY PATCH TORCHAUDIO TO BYPASS TORCHCODEC ---
def my_load(fp, *a, **k):
    d, sr = sf.read(fp, dtype='float32')
    return torch.from_numpy(d.reshape(-1, 1) if d.ndim==1 else d).T, sr

torchaudio.load = my_load
torchaudio.save = lambda filepath, src, sample_rate=None, *a, **k: sf.write(filepath, src.numpy().T, sample_rate if sample_rate else k.get('sample_rate'))
# ----------------------------------------------------

from TTS.api import TTS

class LocalTTSEngine:
    def __init__(self, use_enhance=True, use_assigned_voices=False):
        print("Initializing XTTS-v2 Engine (Patched to bypass torchcodec)...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        self.use_enhance = use_enhance
        self.use_assigned_voices = use_assigned_voices
        self.standard_speakers = ["Claribel Dervla", "Aaron Dreschner", "Daisy Studious", "Craig Gutsy", "Ana Florence", "Gracie Wiseman"]
        self.speaker_mapping = {}
        print(f"XTTS-v2 loaded on {self.device}!")

    def generate_audio(self, text, speaker_id, output_path, reference_audio_path=None, target_language="en", target_duration=None):
        """Generates true voice cloning audio using XTTS-v2."""
        try:
            print(f"Generating XTTS for '{speaker_id}' to say: '{text}' in {target_language}")
        except UnicodeEncodeError:
            print(f"Generating XTTS for '{speaker_id}' in {target_language} (text contains unicode characters)")
        
        # Clean text of any emotion tags since XTTS derives emotion directly from the reference audio!
        text = text.replace("[angry]", "").replace("[sad]", "").replace("[excited]", "").replace("[calm]", "")
        text = text.replace("[ANGRY]", "").replace("[SAD]", "").replace("[EXCITED]", "").replace("[CALM]", "")
        text = text.strip()

        # Assign a distinct built-in voice if using assigned voices
        if self.use_assigned_voices:
            if speaker_id not in self.speaker_mapping:
                # Assign the next available standard speaker
                idx = len(self.speaker_mapping) % len(self.standard_speakers)
                self.speaker_mapping[speaker_id] = self.standard_speakers[idx]
            
            assigned_speaker = self.speaker_mapping[speaker_id]
            print(f"Using assigned built-in voice: {assigned_speaker} for {speaker_id}")
            self.tts.tts_to_file(
                text=text,
                speaker=assigned_speaker,
                language=target_language,
                file_path=output_path
            )
        else:
            # Generate audio directly to file using XTTS-v2 and the cloned voice
            self.tts.tts_to_file(
                text=text,
                speaker_wav=reference_audio_path,
                language=target_language,
                file_path=output_path
            )
        
        # --- RESEMBLE ENHANCE INTEGRATION ---
        if self.use_enhance:
            try:
                print(f"Enhancing {output_path} with resemble-enhance...")
                import pathlib
                # Patch PosixPath for Windows to allow loading Linux models
                if hasattr(pathlib, 'PosixPath'):
                    pathlib.PosixPath = pathlib.WindowsPath
                    
                from resemble_enhance.enhancer.inference import enhance
                
                wav, sr = torchaudio.load(output_path)
                # Ensure mono (average over channels)
                if wav.ndim > 1:
                    wav_mono = wav.mean(dim=0)
                else:
                    wav_mono = wav.squeeze()
                    
                wav_enhanced, new_sr = enhance(
                    wav_mono, 
                    sr, 
                    self.device, 
                    nfe=32,           # Reduced NFE for faster inference and fewer artifacts
                    solver="midpoint", 
                    lambd=0.1,        # Drastically reduced denoising (XTTS is already clean)
                    tau=0.25          # Lower temperature for more stable voice
                )
                
                # Ensure new_sr is an integer (sometimes enhance returns a tensor)
                if hasattr(new_sr, 'item'):
                    new_sr = int(new_sr.item())
                else:
                    new_sr = int(new_sr)
                    
                # Save the enhanced output (needs to be 2D: channels x samples)
                wav_enhanced = wav_enhanced.unsqueeze(0)
                torchaudio.save(output_path, wav_enhanced, new_sr)
                print(f"Successfully enhanced {output_path}")
            except Exception as e:
                print(f"Warning: Failed to enhance audio with resemble-enhance: {e}")
        # ------------------------------------

        return output_path
