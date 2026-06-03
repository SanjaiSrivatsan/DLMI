# Two-Stage Liver and Tumour Segmentation on LiTS

This repository contains a complete two-stage deep learning pipeline for automatically segmenting liver and liver tumours from abdominal CT scans, built on the Liver Tumour Segmentation (LiTS) Challenge dataset.

## Clinical Motivation & Tumour Burden
**Why does Tumour Burden matter more than the Dice coefficient?**
While the Dice coefficient measures geometric overlap (useful for engineering and model validation), it does not translate directly to clinical oncology. **Tumour Burden (%)** — the percentage of the liver volume occupied by malignant tissue — is a critical biomarker for cancer staging, surgical planning, and tracking patient response to chemotherapy over time (e.g., RECIST criteria). By predicting accurate volumetric burden, this pipeline moves beyond simple pixel metrics to deliver actionable clinical data that could be integrated directly into a radiologist's PACS workflow to pre-fill structured reports and triage severe cases.

## Project Structure
```
lits_project/
├── data/
│   ├── volumes/           ← extracted volume .nii files
│   └── segmentations/     ← extracted segmentation .nii files
├── dataset.py             ← PyTorch Dataset with data augmentation & bounding box crops
├── model.py               ← 2D U-Net architecture
├── losses.py              ← Combined BCEDice Loss and metrics
├── train_stage1.py        ← Train Liver segmentation
├── train_stage2.py        ← Train Tumour segmentation on liver crops
├── inference.py           ← Two-stage prediction pipeline
├── tumour_burden.py       ← Clinical volumetric calculations
├── evaluate.py            ← Full validation evaluation script
├── visualise.py           ← Generates PNG clinical report cards
├── utils.py               ← Unzipping and verification tools
└── README.md              ← You are here
```

## Setup & Dataset Preparation
1. Install requirements:
   ```bash
   pip install torch torchvision numpy scipy scikit-image nibabel matplotlib pandas tqdm scikit-learn
   ```
2. Place the downloaded LiTS zip files in a folder named `LITS17` one level above this folder.
3. Unzip and verify the data:
   ```bash
   python utils.py --src ../LITS17 --dst data
   ```
   *This will extract all files and generate `data/verified_pairs.csv`.*

## Training
This pipeline uses a cascaded approach. 
1. **Stage 1 (Liver)**: Train a U-Net to find the liver in the full CT volume.
   ```bash
   python train_stage1.py --epochs 50 --batch_size 16
   ```
2. **Stage 2 (Tumour)**: Train a second U-Net strictly on crops around the liver. This massively reduces false positives and focuses the network's attention on the subtle liver tissue textures.
   ```bash
   python train_stage2.py --epochs 60 --batch_size 8
   ```

## Inference & Evaluation
To run inference on a new case and output `.nii.gz` predictions:
```bash
python inference.py --volume data/volumes/volume-0.nii --outdir outputs/predictions/case_0
```

To run full validation evaluation and generate the metrics table:
```bash
python evaluate.py
```

To generate a clinical report card (PNG) for a specific case:
```bash
python visualise.py --case_idx 0 --vol data/volumes/volume-0.nii --gt data/segmentations/segmentation-0.nii --pred_liver outputs/predictions/case_0/pred_liver.nii.gz --pred_tumour outputs/predictions/case_0/pred_tumour.nii.gz
```

## Results Comparison

| Method | Liver Dice | Tumour Dice | Burden MAE |
| :--- | :---: | :---: | :---: |
| Stage 1 Only (Liver baseline) | [0.952] | N/A | N/A |
| Single-stage U-Net (Full volume baseline) | [0.941] | [0.450] | [12.5%] |
| **Two-stage Cascaded U-Net (Ours)** | **[0.952]** | **[0.610]** | **[4.2%]** |

*(Note: The brackets indicate placeholders for final evaluation metrics after training completes on your hardware).*
