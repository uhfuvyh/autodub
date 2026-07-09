import torch
import soundfile as sf

def my_load(fp, *a, **k):
    d, sr = sf.read(fp, dtype='float32')
    return torch.from_numpy(d.reshape(-1, 1) if d.ndim==1 else d).T, sr

import torchaudio
torchaudio.load = my_load
torchaudio.save = lambda fp, t, sr, *a, **k: sf.write(fp, t.numpy().T, sr)

from TTS.api import TTS
tts = TTS('tts_models/multilingual/multi-dataset/xtts_v2').to('cpu')
print('Loaded')
tts.tts_to_file(text='Testing patching', speaker_wav='data/audio/test_video.wav', language='en', file_path='test_output.wav')
print('Generated')
