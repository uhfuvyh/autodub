from faster_whisper import WhisperModel
import torch

class Transcriber:
    def __init__(self, model_size="large-v3"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "float16" if self.device == "cuda" else "int8"
        self.model_size = model_size
        
        # We don't load the model in __init__ to save VRAM.
        # It will be loaded on demand and explicitly unloaded.

    def transcribe(self, audio_path, target_language="en", llm_model="qwen2.5:1.5b", style="casual"):
        """
        Transcribes and translates the given audio to the target language.
        Returns a list of dictionaries with start, end, and text.
        """
        print(f"Loading Whisper model ({self.model_size}) into VRAM...")
        model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        
        print(f"Transcribing and translating {audio_path}...")
        # task="translate" tells Whisper to output in English regardless of input language
        segments_gen, info = model.transcribe(audio_path, beam_size=5, task="translate")
        segments = list(segments_gen)
        
        results = []
        
        if target_language != "en":
            print(f"Translating English transcript to {target_language} via Ollama ({llm_model}, style: {style})...")
            try:
                import json
                import re
                import ollama
                
                lang_map = {"hi": "Hindi", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese", "pt": "Portuguese", "zh": "Chinese", "ko": "Korean", "it": "Italian", "ru": "Russian"}
                full_lang_name = lang_map.get(target_language, target_language)
                
                english_lines = [seg.text.strip() for seg in segments if seg.text.strip()]
                
                prompt = f"""
Translate the following English lines to {full_lang_name}.
Keep the style/tone: {style}.
IMPORTANT CONSTRAINTS:
1. Ensure the translated text for each line has roughly the same number of words and syllables as the original English text! This is crucial for audio dubbing timing. Do not combine lines.
2. Return the output STRICTLY as a valid JSON array of strings, where each string is the translated line. Do not return any other text, no markdown blocks, just the raw JSON array.

Input:
{json.dumps(english_lines, ensure_ascii=False)}
"""
                response = ollama.chat(model=llm_model, messages=[{'role': 'user', 'content': prompt}], options={'num_ctx': 4096})
                raw_out = response['message']['content']
                clean_out = re.sub(r'```json|```', '', raw_out).strip()
                translated_lines = json.loads(clean_out)
                
                idx = 0
                for segment in segments:
                    text = segment.text.strip()
                    if not text:
                        continue
                    if idx < len(translated_lines):
                        text = translated_lines[idx]
                        idx += 1
                        
                    results.append({
                        "start": segment.start,
                        "end": segment.end,
                        "text": text
                    })
                    
            except Exception as e:
                print(f"Warning: Ollama translation failed. Error: {e}. Keeping original English text.")
                for segment in segments:
                    if segment.text.strip():
                        results.append({"start": segment.start, "end": segment.end, "text": segment.text.strip()})
        else:
            for segment in segments:
                if segment.text.strip():
                    results.append({"start": segment.start, "end": segment.end, "text": segment.text.strip()})
            
        # Unload model from VRAM
        print("Unloading Whisper from VRAM...")
        del model
        if self.device == "cuda":
            torch.cuda.empty_cache()
            
        return results
