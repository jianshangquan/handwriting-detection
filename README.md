# Handwriting Detection

Experiment for recognizing handwritten English characters and digits (OCR / classification).

## Dataset

**Source:** [Handwritten English Characters and Digits](https://www.kaggle.com/datasets/sujaymann/handwritten-english-characters-and-digits) (Sujay Mann)  
**License:** [ODC Attribution License (ODC-By)](https://opendatacommons.org/licenses/by/)

Handwritten uppercase letters (`A`–`Z`), lowercase letters (`a`–`z`), and digits (`0`–`9`) — **62 classes**. Images are PNG, **1200×900**.

Local copy lives under `archive/` (from `archive.zip`):

```
archive/
├── handwritten-english-characters-and-digits/
│   └── combined_folder/
│       ├── train/          # ~2,728 images, one folder per class
│       └── test/           # ~682 images, one folder per class
├── augmented_images/
│   └── augmented_images1/  # ~13,640 augmented images, same 62 classes
└── image_labels.csv        # paths + labels for augmented_images1
```

### Class folders

| Type | Folder names |
|------|----------------|
| Digits | `0` … `9` |
| Uppercase | `A_caps` … `Z_caps` |
| Lowercase | `a` … `z` |

### `image_labels.csv`

Maps relative paths under `augmented_images/augmented_images1/` to labels:

```csv
filename,label
0/0.032.1.augmented.png,0
```

## Setup

1. Keep `archive/` (or unzip `archive.zip` if needed).
2. Prefer `combined_folder/train` and `combined_folder/test` for the original split; use `augmented_images1` + `image_labels.csv` for more training samples.
