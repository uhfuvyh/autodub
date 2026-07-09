import os
import subprocess

class AudioSeparator:
    def __init__(self, output_dir="data/separated"):
        self.output_dir = output_dir
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        os.makedirs(self.output_dir, exist_ok=True)
        
    def separate(self, audio_path):
        """
        Uses Demucs to separate vocals from accompaniment.
        Returns the paths to the vocals and accompaniment tracks.
        """
        print(f"Separating audio: {audio_path}")
        
        # Determine paths
        base_name = os.path.basename(audio_path).split('.')[0]
        out_dir = "data/separated"
        
        # Construct the command using the patched demucs runner
        cmd = [
            "python", "core/run_demucs_patched.py", 
            "--two-stems=vocals", 
            "-n", "htdemucs", 
            "-d", "cpu", 
            "-o", out_dir, 
            audio_path
        ]
        
        try:
            subprocess.run(cmd, check=True)
        except Exception as e:
            print(f"Warning: Demucs separation failed ({e}). Using fallback (original audio as vocals).")
            # Create a blank BGM track and use original audio as vocals
            from pydub import AudioSegment
            orig = AudioSegment.from_file(audio_path)
            bgm = AudioSegment.silent(duration=len(orig))
            
            basename = os.path.splitext(os.path.basename(audio_path))[0]
            fallback_vocals = os.path.join(self.output_dir, f"{basename}_fallback_vocals.wav")
            fallback_bgm = os.path.join(self.output_dir, f"{basename}_fallback_bgm.wav")
            
            orig.export(fallback_vocals, format="wav")
            bgm.export(fallback_bgm, format="wav")
            return fallback_vocals, fallback_bgm
            
        # Demucs output structure: output_dir/htdemucs/{basename}/
        basename = os.path.splitext(os.path.basename(audio_path))[0]
        model_out_dir = os.path.join(self.output_dir, "htdemucs", basename)
        
        vocals_path = os.path.join(model_out_dir, "vocals.wav")
        accompaniment_path = os.path.join(model_out_dir, "no_vocals.wav")
        
        if os.path.exists(vocals_path) and os.path.exists(accompaniment_path):
            return vocals_path, accompaniment_path
        else:
            print("Separated files not found.")
            return None, None
