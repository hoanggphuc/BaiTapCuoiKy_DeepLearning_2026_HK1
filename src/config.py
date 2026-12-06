from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

@dataclass
class AudioConfig:
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "outputs"
    audio_dir: Path = data_dir / "audio"
    metadata_file: Path = data_dir / "meta"/ "metadata.csv"

    #Audio
    sample_rate: int = 22050 #tần số lấy mẫu mặc định
    duration: float = 5.0 #độ dài mặc định của âm thanh
    mono: bool = True #chuyển channel âm thanh sang về 1 channel
    backend: str = "soundfile" #đọc file âm thanh bằng thư viện soundfile

    def __post_init__(self):
        if self.sample_rate <= 0:
            raise ValueError("Sample rate phải là một số nguyên dương.")
        if self.duration <= 0:
            raise ValueError("Duration phải là một số thực dương.")

    @property
    def num_samples(self):
        return round(self.sample_rate * self.duration)

@dataclass
class FeatureConfig:
    n_fft: int = 1024 #kích thước của FFT window
    hop_length: int = 512 #số lượng samples giữa các frames liên tiếp
    n_mels: int = 128 #số lượng dải tần Mel
    norm: bool = True #chuẩn hóa các giá trị của Mel spectrogram về khoảng [0, 1]

    def __post_init__(self):
        if self.n_fft <= 0:
            raise ValueError("n_fft phải là một số nguyên dương.")
        if self.hop_length <= 0:
            raise ValueError("hop_length phải là một số nguyên dương.")
        if self.n_mels <= 0:
            raise ValueError("n_mels phải là một số nguyên dương.")

@dataclass
class ModelConfig:
    in_channels: int = 1
    channels: tuple[int, ...] = (16, 32, 64)
    num_classes: int = 50
    dropout: float = 0.3

    def __post_init__(self):
        if self.in_channels <= 0:
            raise ValueError("in_channels phải là một số nguyên dương")

        if not self.channels or any(c <= 0 for c in self.channels):
            raise ValueError("channels phải là một số nguyên dương")

        if self.num_classes <= 1:
            raise ValueError("num_classes phải lớn hơn 1")

        if not 0 <= self.dropout < 1:
            raise ValueError("dropout phải trong khoảng [0, 1)")

@dataclass
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    optimizer: str = "adam"
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self):
        if self.batch_size <= 0:
            raise ValueError("batch_size phải là một số nguyên dương.")
        if self.epochs <= 0:
            raise ValueError("epochs phải là một số nguyên dương.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate phải là một số thực dương.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay phải là một số thực không âm.")
        if self.optimizer not in ["adam", "adamw", "sgd"]:
            raise ValueError("optimizer phải là một trong các giá trị: 'adam', 'adamw', 'sgd'.")


@dataclass
class CRNNConfig:
    in_channels: int = 1
    cnn_channels: tuple[int, ...] = (16, 32, 64)

    rnn_hidden_size: int = 128
    rnn_layers: int = 1
    bidirectional: bool = True

    dropout: float = 0.3
    rnn_dropout: float = 0.0

    num_classes: int = 50

    def __post_init__(self):
        if self.in_channels <= 0:
            raise ValueError("in_channels must be positive")

        if not self.cnn_channels or any(
            c <= 0 for c in self.cnn_channels
        ):
            raise ValueError("Invalid cnn_channels")

        if self.rnn_hidden_size <= 0:
            raise ValueError("rnn_hidden_size must be positive")

        if self.rnn_layers <= 0:
            raise ValueError("rnn_layers must be positive")

        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1")

        if not 0 <= self.dropout < 1:
            raise ValueError("Invalid dropout")

        if not 0 <= self.rnn_dropout < 1:
            raise ValueError("Invalid rnn_dropout")


@dataclass
class AugmentationConfig:
    # Time Shift
    p_shift: float = 0.5
    max_shift_seconds: float = 0.2

    # Additive Gaussian Noise
    p_noise: float = 0.5
    snr_min_db: float = 15.0
    snr_max_db: float = 30.0

    # Random Gain
    p_gain: float = 0.0
    max_gain_db: float = 6.0

    # Spectrogram Augmentation
    p_spec: float = 0.5
    freq_mask_param: int = 12
    time_mask_param: int = 20

    def __post_init__(self):
        probabilities = [
            self.p_shift,
            self.p_noise,
            self.p_gain,
            self.p_spec
        ]

        if any(not 0 <= p <= 1 for p in probabilities):
            raise ValueError(
                "Augmentation probabilities must be in [0, 1]"
            )

        if self.max_shift_seconds < 0:
            raise ValueError("Invalid max_shift_seconds")

        if self.max_gain_db < 0:
            raise ValueError("Invalid max_gain_db")

        if self.snr_min_db > self.snr_max_db:
            raise ValueError("Invalid SNR range")

        if self.freq_mask_param < 0 or self.time_mask_param < 0:
            raise ValueError("Invalid mask parameters")
