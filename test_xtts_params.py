import inspect
from TTS.api import TTS

sig = inspect.signature(TTS.tts_to_file)
print("tts_to_file signature:", sig)
