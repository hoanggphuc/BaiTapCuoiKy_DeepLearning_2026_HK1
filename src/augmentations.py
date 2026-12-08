
import random

import torch
import torchaudio.transforms as T


class WaveformAugment:
    """
    Random waveform augmentations.

    Input and output: [channels, samples]
    """

    def __init__(self, config, sample_rate):
        self.cfg = config
        self.sample_rate = sample_rate

    def __call__(self, waveform):
        x = waveform.clone()

        # 1. Random Time Shift
        if random.random() < self.cfg.p_shift:
            max_shift = min(
                int(round(
                    self.cfg.max_shift_seconds
                    * self.sample_rate
                )),
                x.size(-1) - 1
            )

            if max_shift > 0:
                shift = random.randint(
                    -max_shift,
                    max_shift
                )

                shifted = torch.zeros_like(x)

                if shift > 0:
                    shifted[..., shift:] = x[..., :-shift]

                elif shift < 0:
                    shifted[..., :shift] = x[..., -shift:]

                else:
                    shifted = x

                x = shifted

        # 2. Random Gain
        if random.random() < self.cfg.p_gain:
            gain_db = random.uniform(
                -self.cfg.max_gain_db,
                self.cfg.max_gain_db
            )

            gain = 10 ** (gain_db / 20)

            x = (x * gain).clamp(-1.0, 1.0)

        # 3. Gaussian Noise with controlled SNR
        if random.random() < self.cfg.p_noise:
            active = (x.abs() > 1e-4).any(dim=0).nonzero()

            if active.numel() > 0:
                start = active[0].item()
                end = active[-1].item() + 1
                seg = x[..., start:end]
                signal_rms = seg.square().mean().sqrt()

                if signal_rms.item() > 1e-7:
                    noise = torch.randn_like(seg)
                    noise = noise / noise.square().mean().sqrt().clamp_min(1e-8)

                    snr_db = random.uniform(
                        self.cfg.snr_min_db,
                        self.cfg.snr_max_db
                    )

                    noise_scale = signal_rms / (10 ** (snr_db / 20))

                    x = x.clone()
                    x[..., start:end] = seg + noise * noise_scale

        return x


class SpectrogramAugment:
    """
    SpecAugment using frequency and time masking.

    Input and output: [1, n_mels, time_frames]
    """

    def __init__(self, config):
        self.cfg = config

        self.freq_mask = T.FrequencyMasking(
            freq_mask_param=config.freq_mask_param
        )

        self.time_mask = T.TimeMasking(
            time_mask_param=config.time_mask_param
        )

    def __call__(self, features):
        x = features.clone()

        if random.random() < self.cfg.p_spec:
            # Frequency masking
            if self.cfg.freq_mask_param > 0:
                x = self.freq_mask(x)

            # Time masking
            if self.cfg.time_mask_param > 0:
                x = self.time_mask(x)

        return x
