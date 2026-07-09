import os
import argparse
from core.separator import AudioSeparator
from core.transcriber import Transcriber
from core.diarizer import Diarizer
from core.tts_engine import LocalTTSEngine
from core.mixer import AudioMixer
import ffmpeg

def main():
    parser = argparse.ArgumentParser(description="AutoDub - Automated Anime Dubbing")
    parser.add_argument("input_video", help="Path to the input Japanese/Chinese video file")
    parser.add_argument("--output", default="dubbed_output.mp4", help="Path to the final dubbed video")
    parser.add_argument('--target', type=str, default='hi', help='Target language code (e.g., hi, es, fr)')
    parser.add_argument('--resume', action='store_true', help='Resume from saved transcript.json')
    parser.add_argument('--llm', type=str, default='llama3.2', help='Local Ollama LLM to use for translation (e.g., llama3.2, qwen2.5)')
    parser.add_argument('--style', type=str, default='casual', help='Translation style/tone (e.g., casual, serious, chill)')
    parser.add_argument('--no-enhance', action='store_true', help='Disable resemble-enhance audio post-processing')
    parser.add_argument('--assigned-voices', action='store_true', help='Assign distinct built-in XTTS voices instead of cloning from video')
    args = parser.parse_args()

    input_video = args.input_video
    output_video = args.output
    
    # Create necessary directories
    os.makedirs("data/audio", exist_ok=True)
    os.makedirs("data/tts_clips", exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(input_video))[0]
    extracted_audio = f"data/audio/{base_name}.wav"

    print("=== STEP 1: Extracting Audio from Video ===")
    if not os.path.exists(extracted_audio):
        (
            ffmpeg
            .input(input_video)
            .output(extracted_audio, acodec='pcm_s16le', ac=2, ar='44100')
            .overwrite_output()
            .run(quiet=True)
        )
    print(f"Extracted audio to {extracted_audio}")

    print("\n=== STEP 2: Separating Vocals and Background Music ===")
    separator = AudioSeparator()
    
    if args.resume:
        print("\n=== RESUMING FROM SAVED TRANSCRIPT ===")
        import json
        transcript_file = "data/transcript.json"
        with open(transcript_file, "r", encoding="utf-8") as f:
            transcripts = json.load(f)
            
        model_out_dir = f"data/separated/htdemucs/{base_name}"
        vocals_path = os.path.join(model_out_dir, "vocals.wav")
        if not os.path.exists(vocals_path):
            vocals_path = f"data/separated/{base_name}_fallback_vocals.wav"
            if not os.path.exists(vocals_path):
                vocals_path = f"data/audio/{base_name}.wav"
                
        bgm_path = os.path.join(model_out_dir, "no_vocals.wav")
        if not os.path.exists(bgm_path):
            bgm_path = f"data/separated/{base_name}_fallback_bgm.wav"
            if not os.path.exists(bgm_path):
                bgm_path = f"data/audio/{base_name}.wav"
        
        goto_step5b = True
    else:
        goto_step5b = False
        vocals_path, bgm_path = separator.separate(extracted_audio)
        if not vocals_path:
            print("Error during audio separation. Exiting.")
            return

    if not goto_step5b:
        print("\n=== STEP 3: Transcription and Translation ===")
        # Initialize transcriber
        transcriber = Transcriber(model_size="small") # using small to save VRAM and time
        transcripts = transcriber.transcribe(vocals_path, target_language=args.target, llm_model=args.llm, style=args.style)

        print("\n=== STEP 4: Diarization (Speaker Identification) ===")
        diarizer = Diarizer()
        speaker_segments = diarizer.diarize(vocals_path)

        print("\n=== STEP 5: Merging Transcripts and Diarization ===")
        # Simple midpoint matching: find which speaker was talking during the transcript's timeframe
        for t in transcripts:
            t_midpoint = (t['start'] + t['end']) / 2.0
            t['speaker'] = "Unknown"
            for s in speaker_segments:
                if s['start'] <= t_midpoint <= s['end']:
                    t['speaker'] = s['speaker']
                    break

        # Save transcript for manual editing
        import json
        transcript_file = "data/transcript.json"
        with open(transcript_file, "w", encoding="utf-8") as f:
            json.dump(transcripts, f, ensure_ascii=False, indent=4)
        
        print(f"\n[PAUSE] Transcript saved to {transcript_file}")
        print("You can now open this file and make small changes to the text (e.g. make it less formal).")
        print("You can also add EMOTION TAGS anywhere in the text: [angry], [sad], [excited], [calm]")
        print("Run 'python main.py test_video.mp4 --target hi --resume' to continue TTS generation once you are done editing.")
        return

    from pydub import AudioSegment
    vocals_audio = AudioSegment.from_file(vocals_path)
    os.makedirs("data/refs", exist_ok=True)

    print("\n=== STEP 5.5: Extracting Speaker Reference Clips ===")
    speaker_refs = {}
    if not args.assigned_voices:
        for speaker in set([t.get('speaker', 'Unknown') for t in transcripts]):
            # Find the longest segment for this speaker
            speaker_segments = [t for t in transcripts if t.get('speaker', 'Unknown') == speaker]
            if not speaker_segments:
                continue
            longest_segment = max(speaker_segments, key=lambda x: x['end'] - x['start'])
            
            ref_path = f"data/refs/{base_name}_{speaker}_ref.wav"
            if not os.path.exists(ref_path):
                start_ref_ms = max(0, int((longest_segment['start'] - 0.5) * 1000))
                end_ref_ms = int((longest_segment['end'] + 0.5) * 1000)
                if end_ref_ms - start_ref_ms < 3000:
                    end_ref_ms = start_ref_ms + 3000
                # Ensure we don't go out of bounds
                end_ref_ms = min(end_ref_ms, len(vocals_audio))
                vocals_audio[start_ref_ms:end_ref_ms].export(ref_path, format="wav")
            speaker_refs[speaker] = ref_path
    else:
        print("Skipping extraction, using standard built-in XTTS voices instead!")

    print("\n=== STEP 6: TTS Generation (Zero-Shot Voice Cloning) ===")
    tts_engine = LocalTTSEngine(use_enhance=not args.no_enhance, use_assigned_voices=args.assigned_voices)
    generated_clips = []
    
    for i, t in enumerate(transcripts):
        clip_path = f"data/tts_clips/{base_name}_clip_{i}.wav"
        speaker = t.get('speaker', 'Unknown')
        ref_path = speaker_refs.get(speaker, vocals_path) if not args.assigned_voices else None
        
        if not os.path.exists(clip_path):
            target_duration = t['end'] - t['start']
            tts_engine.generate_audio(t['text'], speaker, clip_path, reference_audio_path=ref_path, target_language=args.target, target_duration=target_duration)
            
        generated_clips.append({
            "path": clip_path,
            "start": t['start'],
            "end": t['end']
        })

    print("\n=== STEP 7: Mixing Audio ===")
    mixer = AudioMixer()
    final_audio_path = f"data/audio/{base_name}_final_mixed.wav"
    mixer.mix_audio(bgm_path, generated_clips, final_audio_path)

    print("\n=== STEP 8: Final Video Assembly ===")
    import subprocess
    cmd = [
        "ffmpeg", "-y",
        "-i", input_video,
        "-i", final_audio_path,
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        output_video
    ]
    print(f"Merging {final_audio_path} with {input_video} into {output_video}...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    print(f"\nSUCCESS! Fully dubbed anime saved to {output_video}")

if __name__ == "__main__":
    main()
