# AutoDub - Automated Anime Dubbing

AutoDub is a powerful, automated tool for dubbing anime (and other videos) from Japanese/Chinese into other languages (e.g., Hindi, Spanish, French). It handles the entire pipeline from separating background music and vocals, transcribing and translating the dialog, identifying speakers, generating new cloned voices, and remixing everything into a final video.

## Features

- **Audio Separation**: Uses `demucs` to isolate vocals from background music and sound effects.
- **Transcription & Translation**: Leverages `faster-whisper` for fast transcription and local LLMs (via Ollama) for context-aware translations.
- **Speaker Diarization**: Uses `pyannote.audio` to identify who is speaking and when.
- **Voice Cloning (Zero-Shot TTS)**: Uses Coqui TTS (XTTS) to clone speaker voices and generate dubbed audio.
- **Audio Enhancement**: Applies `resemble-enhance` to improve the quality of generated TTS.
- **Seamless Mixing**: Mixes the new dubbed vocals back with the original background audio and muxes it with the original video.

## Prerequisites

- Python 3.9+
- FFmpeg installed and added to system PATH
- An active HuggingFace token (for Pyannote speaker diarization)
- (Optional) Local LLM running via Ollama (e.g., `llama3.2`, `qwen2.5`) for translations
- Minimax API key (if using Minimax for LLM translations instead of Ollama)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/autodub.git
   cd autodub
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure your environment variables:
   Copy the example environment file and fill in your keys:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your HuggingFace access token and Minimax API key (if applicable).

## Usage & Workflows

### Basic Dubbing

To dub a video into Hindi (default):
```bash
python main.py path/to/your/video.mp4 --target hi
```

### Dubbing into Other Languages

Use the `--target` flag with the language code (e.g., `es` for Spanish, `fr` for French, `en` for English):
```bash
python main.py path/to/your/video.mp4 --target es
```

### Changing the Translation Style

You can instruct the LLM to use a different tone using `--style`:
```bash
python main.py path/to/your/video.mp4 --style casual
```

### Pausing and Resuming for Manual Edits

AutoDub allows you to pause the process, manually edit the transcript/translation (to fix errors or add emotion tags like `[angry]`, `[sad]`), and resume.

1. The script will automatically pause after step 5 and save a `data/transcript.json` file.
2. Edit `data/transcript.json` to correct translations or add emotion tags.
3. Resume the process:
   ```bash
   python main.py path/to/your/video.mp4 --target hi --resume
   ```

### Other Options

- `--llm`: Choose a different local Ollama model for translation (default: `llama3.2`).
- `--no-enhance`: Disable `resemble-enhance` audio post-processing to speed up generation.
- `--assigned-voices`: Use distinct built-in XTTS voices instead of zero-shot cloning from the video.

## Architecture & Pipeline

1. **Extraction**: `ffmpeg` extracts the audio track.
2. **Separation**: `AudioSeparator` (Demucs) splits the audio into vocals and background music.
3. **Transcription**: `Transcriber` (Faster-Whisper) gets the original text, and an LLM translates it.
4. **Diarization**: `Diarizer` (Pyannote) segments the audio by speaker.
5. **Merging**: Transcripts are matched to speakers based on timestamps.
6. **TTS Generation**: `LocalTTSEngine` clones voices and generates the translated audio.
7. **Mixing**: `AudioMixer` combines the new TTS with the original background music.
8. **Assembly**: The final audio is muxed with the original video using `ffmpeg`.
