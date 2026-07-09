import sys
import torch
import soundfile as sf
import torchaudio

# Monkey patch torchaudio to bypass torchcodec
def my_load(fp, *a, **k):
    d, sr = sf.read(fp, dtype='float32')
    return torch.from_numpy(d.reshape(-1, 1) if d.ndim==1 else d).T, sr

torchaudio.load = my_load
torchaudio.save = lambda filepath, src, sample_rate=None, *a, **k: sf.write(filepath, src.numpy().T, sample_rate if sample_rate else k.get('sample_rate'))

# Now import and run demucs main
from demucs.separate import main

if __name__ == '__main__':
    # When this script is run, it acts exactly like `python -m demucs`
    main()
