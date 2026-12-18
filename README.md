## Lịch sử thí nghiệm
<a href="[https://example.com](https://docs.google.com/spreadsheets/d/140b4z4n9gk1G3Eo3R2UkbvNtYcdnzCc0q4vCUy2pvsI/edit?usp=sharing)" target="_blank">[Mở trong tab mới](https://docs.google.com/spreadsheets/d/140b4z4n9gk1G3Eo3R2UkbvNtYcdnzCc0q4vCUy2pvsI/edit?usp=sharing)</a>
## Cấu trúc thư mục

```text
ESC50_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── src/                        # mã nguồn (package)
│   ├── __init__.py
│   ├── config.py               # cấu hình audio, feature, augmentation
│   ├── audio.py                # đọc WAV, mono, resample, pad/trim
│   ├── features.py             # log-mel spectrogram, chuẩn hóa
│   ├── augmentations.py        # augmentation waveform và spectrogram
|   ├── dataset.py              # metadata, chia fold, Dataset/DataLoader
│   ├── models/
│       ├── cnn.py                  # CNN baseline
│       ├── crnn.py                  # CRNN baseline
│       ├── crnn_improved.py        # CRNN điều chỉnh , sử dụng trong thí nghiệm
│   ├── engine.py               # optimizer, huấn luyện, mixup
│   ├── evaluate.py             # metrics, confusion matrix, đồ thị
│   └── utils.py                # seed, checkpoint, history
├── data/                       # không có trong repo
│   ├── audio/                  # 2000 file .wav
│   └── meta/metadata.csv
├── notebooks/
│   ├── E0.ipynb ... E13.ipynb  # mỗi thí nghiệm một notebook
│   └── figures.ipynb           # hình cho báo cáo
└── outputs/
    └── experiments/
        └── E6_crnn_aug_mel128_tp222/
            ├── config.json
            ├── per_fold_metrics.csv
            ├── summary_mean_std.csv
            └── fold1/ ... fold5/
                ├── history.csv
                ├── test_metrics.json
                └── y_true.npy, y_pred.npy
```

| Thư mục | Nội dung |
|---|---|
| `src/` | Toàn bộ logic xử lý dữ liệu, mô hình, huấn luyện, đánh giá |
| `data/` | Dữ liệu ESC-50 (audio.wav, metadata)|
| `notebooks/` | Chạy thí nghiệm E0 đến E13 và vẽ hình |
| `outputs/experiments/` | Kết quả từng thí nghiệm, mỗi fold một thư mục |

