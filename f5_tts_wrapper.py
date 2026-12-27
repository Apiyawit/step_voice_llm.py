import runpy
import sys

import soundfile
import torch
import torchaudio


def _load_audio(path):
    audio, sample_rate = soundfile.read(
        path,
        dtype="float32",
        always_2d=True,
    )
    return torch.from_numpy(audio.T.copy()), sample_rate


torchaudio.load = _load_audio
sys.argv[0] = "f5_tts.infer.infer_cli"
runpy.run_module("f5_tts.infer.infer_cli", run_name="__main__")
