import os
import subprocess
from pydub import AudioSegment

class AudioMixer:
    def __init__(self):
        pass

    def time_stretch(self, audio_path, target_duration):
        """
        Stretches audio to match the target duration exactly using ffmpeg's atempo filter.
        atempo uses WSOLA which avoids the robotic/metallic sounds of a standard Phase Vocoder.
        """
        temp_audio = AudioSegment.from_file(audio_path)
        current_duration = len(temp_audio) / 1000.0
        
        rate = current_duration / target_duration
        if abs(rate - 1.0) < 0.05:
            return audio_path
            
        print(f"Stretching {audio_path}: {current_duration:.2f}s -> {target_duration:.2f}s (Rate: {rate:.2f}x)")
        
        # ffmpeg atempo is limited to 0.5 to 2.0 per filter. 
        # If we need more, we chain them.
        atempo_filters = []
        remaining_rate = rate
        while remaining_rate > 2.0:
            atempo_filters.append("atempo=2.0")
            remaining_rate /= 2.0
        while remaining_rate < 0.5:
            atempo_filters.append("atempo=0.5")
            remaining_rate /= 0.5
            
        if remaining_rate != 1.0:
            atempo_filters.append(f"atempo={remaining_rate}")
            
        filter_str = ",".join(atempo_filters)
        out_path = audio_path.replace(".wav", "_stretched.wav")
        
        cmd = [
            "ffmpeg", "-y",
            "-i", audio_path,
            "-filter:a", filter_str,
            out_path
        ]
        
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path

    def mix_audio(self, bgm_path, generated_clips, output_path):
        """
        generated_clips is a list of dicts:
        [{"path": "tts_clip_1.wav", "start": 1.5, "end": 3.0}, ...]
        """
        print(f"Loading background music track: {bgm_path}")
        master_audio = AudioSegment.from_file(bgm_path)
        
        print(f"Mixing {len(generated_clips)} generated vocal clips onto the master timeline...")
        for clip in generated_clips:
            clip_path = clip['path']
            start_ms = int(clip['start'] * 1000)
            target_duration = clip['end'] - clip['start']
            
            # Stretch audio using ffmpeg atempo
            stretched_path = self.time_stretch(clip_path, target_duration)
            
            # Load the stretched voice clip
            voice_clip = AudioSegment.from_file(stretched_path)
            
            # Overlay the voice clip onto the master track at the precise start time
            master_audio = master_audio.overlay(voice_clip, position=start_ms)
            
        print(f"Exporting final mixed audio to {output_path}...")
        master_audio.export(output_path, format="wav")
        return output_path
