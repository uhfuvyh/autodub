import json
import re
import ollama

def is_english(text):
    # A simple check: if more than half the characters are standard ASCII letters, it's likely English
    letters = len(re.findall(r'[a-zA-Z]', text))
    if len(text) == 0: return False
    return (letters / len(text)) > 0.5

def translate_chunks():
    print("Loading transcript.json...")
    with open("data/transcript.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    lines_to_translate = []
    indices = []
    
    for i, item in enumerate(data):
        if is_english(item["text"]):
            lines_to_translate.append(item["text"])
            indices.append(i)
            
    print(f"Found {len(lines_to_translate)} untranslated English lines. Translating in chunks of 10...")
    
    chunk_size = 10
    for i in range(0, len(lines_to_translate), chunk_size):
        chunk_lines = lines_to_translate[i:i+chunk_size]
        chunk_indices = indices[i:i+chunk_size]
        
        prompt = f"""
Translate the following English lines to Hindi.
Keep the style/tone: casual.
IMPORTANT CONSTRAINTS:
1. Ensure the translated text for each line has roughly the same number of words and syllables as the original English text! This is crucial for audio dubbing timing. Do not combine lines.
2. Return the output STRICTLY as a valid JSON array of strings, where each string is the translated line. Do not return any other text, no markdown blocks, just the raw JSON array.

Input:
{json.dumps(chunk_lines, ensure_ascii=False)}
"""
        print(f"Translating chunk {i//chunk_size + 1} / {(len(lines_to_translate) + chunk_size - 1) // chunk_size}...")
        try:
            response = ollama.chat(model="llama3.2", messages=[{'role': 'user', 'content': prompt}], options={'num_ctx': 4096})
            raw_out = response['message']['content']
            clean_out = re.sub(r'```json|```', '', raw_out).strip()
            translated_lines = json.loads(clean_out)
            
            for j, translated_text in enumerate(translated_lines):
                if j < len(chunk_indices):
                    data[chunk_indices[j]]["text"] = translated_text
        except Exception as e:
            print(f"Failed to translate chunk: {e}")
            
    print("Saving updated transcript.json...")
    with open("data/transcript.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print("Done!")

if __name__ == "__main__":
    translate_chunks()
