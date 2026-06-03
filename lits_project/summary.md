# LiTS Two-Stage Segmentation Project: Detailed Summary & Process Outline

## 1. Project Overview
This project presents an end-to-end deep learning pipeline for automatically segmenting the liver and malignant liver tumours from 3D abdominal Computed Tomography (CT) scans. Built on the **Liver Tumour Segmentation (LiTS) Challenge 2017** dataset, the system tackles extreme class imbalance and variable anatomical morphology using a **cascaded Two-Stage 2D U-Net** architecture. 

Beyond pixel-wise segmentation, this pipeline generates highly actionable clinical biomarkers, specifically extracting real-world **Tumour Burden (%)** and distinct lesion counts by parsing physical voxel dimensions from NIfTI headers.

---

## 2. Dataset Details
- **Source**: Liver Tumour Segmentation (LiTS) Challenge.
- **Data Modality**: Contrast-enhanced abdominal CT scans.
- **Format**: NIfTI (`.nii` / `.nii.gz`). The NIfTI header stores crucial spatial metadata (`pixdim`), indicating the physical dimensions (in millimeters) of each voxel.
- **Size**: 131 training volumes.
- **Labels**: 
  - `0`: Background (Healthy organs, bone, air, blood vessels)
  - `1`: Liver parenchyma (Healthy liver tissue)
  - `2`: Liver tumours (e.g., Hepatocellular Carcinomas, metastases)
- **Core Challenges**: 
  - **Massive Class Imbalance**: Tumour voxels represent `< 1%` of the total CT volume.
  - **Variable Spacing**: Z-axis (slice thickness) varies between 0.45mm and 6.0mm.
  - **Low Contrast**: Tumours often share identical Hounsfield Unit (HU) densities with adjacent healthy liver tissue.

---

## 3. Data Preprocessing & Pipeline Architecture

### 3.1 Preprocessing Pipeline
1. **HU Windowing**: Raw CT voxel intensities (Hounsfield Units) range from -1000 (air) to +1000 (bone). The pipeline clamps intensities strictly to **[-100, 400] HU**, which isolates soft tissue contrast and forces bone/air to pure white/black.
2. **Min-Max Normalisation**: The clamped HU values are linearly scaled to a `[0, 1]` float range to ensure stable neural network gradients.
3. **Data Augmentations**: Applied dynamically during training via `torchvision.transforms.functional`:
   - Random Horizontal & Vertical Flips ($p=0.5$).
   - Random Rotations ($\pm 15^\circ$).
   - Random Brightness and Contrast Jitter ($\pm 10\%$).
4. **Data Splitting Strategy**: To prevent data leakage, the 80% training / 20% validation split is performed strictly at the **case-level** (using `random.seed(42)`). Randomly splitting 2D slices would allow adjacent slices from the same patient to appear in both train and validation sets, artificially inflating metrics.

### 3.2 U-Net Architecture (The Model)
The backbone for both stages is a modular **2D U-Net**.
- **Depth**: 4 levels of spatial downsampling.
- **Base Features**: 32 filters in the initial layer, doubling at each downsampling step (32 $\rightarrow$ 64 $\rightarrow$ 128 $\rightarrow$ 256 $\rightarrow$ 512).
- **Encoder (Contracting Path)**:
  - Utilizes `DoubleConv` blocks: `Conv2d(3x3)` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU` (repeated twice).
  - Spatial reduction via `MaxPool2d(2x2)`.
- **Decoder (Expanding Path)**:
  - Upsampling via Bilinear Interpolation (`Upsample(mode='bilinear')`).
  - Channel reduction via `Conv2d(1x1)`.
  - Skip connections concatenate high-resolution encoder feature maps with upsampled decoder maps. Padding is dynamically applied if dimensions mismatch due to pooling arithmetic.
  - Passes through a `DoubleConv` block.
- **Output Layer**: A final `Conv2d(1x1)` outputs raw logits, which are activated via Sigmoid to produce binary probabilities.

### 3.3 Stage 1: Liver Detection
- **Objective**: Detect the liver boundary across the entire abdominal slice.
- **Input**: Full 512x512 axial slices.
- **Filtering**: To accelerate training, slices containing zero liver pixels are discarded during dataset initialization.
- **Loss**: `0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss`.
- **Optimizer**: AdamW ($lr=1e^{-4}$, weight decay=$1e^{-5}$).
- **Scheduler**: `OneCycleLR` for cosine annealing and warmup.

### 3.4 Stage 2: Tumour Detection (The Cascade)
- **Objective**: Detect malignant tumours exclusively within the liver.
- **The Cascade Mechanism**: The network is trained **only on cropped slices** derived from the ground-truth liver bounding box. By completely removing background anatomy (stomach, kidneys, heart), the network focuses 100% of its capacity on subtle liver texture variations, massively reducing false positives.
- **Input**: 256x256 crops.
- **Imbalance Handling**: A highly weighted Binary Cross-Entropy loss (`pos_weight=20.0`) is employed. Because tumour pixels are exceptionally rare even within the liver crop, this severely penalizes false negatives.

---

## 4. Inference & Clinical Evaluation

### 4.1 Two-Stage Inference Execution
When processing a novel, unseen CT volume:
1. The raw volume is passed slice-by-slice through **Stage 1 (Liver U-Net)**.
2. The resulting 3D liver mask is wrapped in a bounding box, heavily padded by 10 voxels in all directions to ensure no boundary tumours are clipped.
3. The raw CT volume is cropped to this bounding box, padded to ensure dimensions are multiples of 16 (required for U-Net max pooling), and passed through **Stage 2 (Tumour U-Net)**.
4. The localized tumour predictions are mapped backwards into the global 3D coordinate space of the original CT matrix.
5. Tumour predictions falling outside the Stage 1 liver mask are zeroed out as false positives.

### 4.2 Clinical Volumetric Metrics
Engineering metrics like the Dice Coefficient do not translate perfectly to clinical oncology. The pipeline parses the NIfTI header (`nii.header.get_zooms()`) to extract real-world voxel dimensions ($dx, dy, dz$ in mm).
- **Voxel Volume**: $dx \times dy \times dz$ (converted to cm³ / mL).
- **Tumour Burden (%)**: Calculated as `(Tumour Volume cm³ / Liver Volume cm³) * 100`. This directly correlates with RECIST staging criteria.
- **Lesion Counting**: SciPy's `ndimage.label` connected component analysis accurately counts the distinct focal lesions in the 3D space and identifies the largest lesion volume.

---

## 5. Visualisation Reporting
The `visualise.py` module generates a rich PNG clinical report for radiologists.
- **2D Overlays**: Extracts 3 representative axial slices, displaying the raw CT adjacent to Ground Truth and Predicted overlays (Liver = Green, Tumour = Red, alpha=0.4).
- **3D Surface Rendering**: Applies the Marching Cubes algorithm (`skimage.measure.marching_cubes`) to extract 3D mesh vertices and faces from the binary masks. Rendered using `mpl_toolkits.mplot3d` (translucent green for the liver, solid red for the tumours).
- **Metrics Footer**: Summarises the exact cm³ volumes, burden percentages, and lesion counts.

---

## Image Insertion Guide for the Academic Report

When compiling the final PDF or HTML version of `academic_report.md`, insert the generated images in the following locations:

1. **Chapter 3: Proposed Methodology**  
   *Under section "3.1 Architecture in Nutshell"*
   - **Insert Image**: A block diagram or flowchart showing the cascade (Raw CT $\rightarrow$ Liver U-Net $\rightarrow$ Bounding Box $\rightarrow$ Crop $\rightarrow$ Tumour U-Net $\rightarrow$ 3D Reconstruction).

2. **Chapter 4: Performance Evaluation**  
   *Under section "4.3 Results and Analysis" (after Table 4.3)*
   - **Insert Image**: `outputs/stage1_curves.png`
   - **Insert Image**: `outputs/stage2_curves.png`
   - **Caption**: *Figure 4.1 — Training and Validation Loss/Dice Curves for Stage 1 (left) and Stage 2 (right).*

3. **Chapter 4: Performance Evaluation**  
   *At the very end of Chapter 4, after Table 4.5 analysis*
   - **Insert Image**: `outputs/report_case_[idx].png` (Generated via visualisation).
   - **Caption**: *Figure 4.2 — Clinical Report Card Visualization. Top row displays raw CT. Middle rows display ground truth and predicted overlay masks (Green: Liver, Red: Tumour). Bottom row illustrates a 3D marching cubes surface rendering of the detected organs.*

4. **Chapter 4: Performance Evaluation**  
   *Under section "4.3 Results and Analysis" (after Table 4.4)*
   - **Insert Image**: `outputs/burden_scatter.png` (Generated by running evaluation).
   - **Caption**: *Figure 4.3 — Scatter plot of Predicted vs. Ground Truth Tumour Burden demonstrating strong linear correlation.*
