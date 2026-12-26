import math
from fractions import Fraction

import pytest
import torch

from torch_pitch_shift import pitch_shift


def measure_frequency(audio, sample_rate):
    audio = audio[sample_rate // 4 : -sample_rate // 4]
    n = 1 << 20
    spectrum = torch.fft.rfft(audio * torch.hann_window(len(audio)), n).abs()
    return spectrum.argmax().item() * sample_rate / n


@pytest.mark.parametrize("sample_rate", [16000, 22050, 44100, 48000])
@pytest.mark.parametrize("shift", [-11, -3, 0, 1, 4.37, 12, Fraction(3, 2)])
def test_shifts_a_tone_to_the_right_pitch(sample_rate, shift):
    time = torch.arange(2 * sample_rate) / sample_rate
    tone = torch.sin(2 * math.pi * 440 * time)[None, None]
    shifted = pitch_shift(tone, shift, sample_rate)
    assert shifted.shape == tone.shape

    ratio = shift if isinstance(shift, Fraction) else 2 ** (shift / 12)
    measured = measure_frequency(shifted[0, 0], sample_rate)
    assert abs(1200 * math.log2(measured / (440 * ratio))) < 1
