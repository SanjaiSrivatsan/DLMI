#!/bin/bash
set -e

LOG_FILE="outputs/pipeline_run.log"
mkdir -p outputs

echo "=== Installing Dependencies ===" | tee $LOG_FILE
python3 -m pip install torch torchvision numpy scipy scikit-image nibabel matplotlib pandas tqdm scikit-learn --break-system-packages 2>&1 | tee -a $LOG_FILE

echo -e "\n=== Extracting Dataset ===" | tee -a $LOG_FILE
python3 utils.py --src ../LITS17 --dst data 2>&1 | tee -a $LOG_FILE

echo -e "\n=== Starting Two-Stage LiTS Pipeline ===" | tee -a $LOG_FILE
echo "Running Stage 1 (Liver U-Net)..." | tee -a $LOG_FILE
# Running with 2 epochs for demonstration. Change to 50 for full training.
python3 train_stage1.py --epochs 2 --batch_size 8 2>&1 | tee -a $LOG_FILE

echo -e "\n=== Stage 1 Complete ===" | tee -a $LOG_FILE
echo "Running Stage 2 (Tumour U-Net)..." | tee -a $LOG_FILE
python3 train_stage2.py --epochs 2 --batch_size 4 2>&1 | tee -a $LOG_FILE

echo -e "\n=== Stage 2 Complete ===" | tee -a $LOG_FILE
echo "Running Validation Evaluation..." | tee -a $LOG_FILE
python3 evaluate.py 2>&1 | tee -a $LOG_FILE

echo -e "\n=== Evaluation Complete ===" | tee -a $LOG_FILE

# Get the first volume file for inference
TEST_VOL=$(ls data/volumes/volume-*.nii* | head -n 1)
CASE_NUM=$(basename $TEST_VOL | grep -o -E '[0-9]+' | head -1)

echo "Running Inference on Case $CASE_NUM..." | tee -a $LOG_FILE
python3 inference.py --volume $TEST_VOL --outdir outputs/predictions/case_$CASE_NUM 2>&1 | tee -a $LOG_FILE

TEST_GT=$(echo $TEST_VOL | sed 's/volumes/segmentations/' | sed 's/volume-/segmentation-/')
PRED_LIVER="outputs/predictions/case_$CASE_NUM/pred_liver.nii.gz"
PRED_TUMOUR="outputs/predictions/case_$CASE_NUM/pred_tumour.nii.gz"

echo "Generating Clinical Report Card for Case $CASE_NUM..." | tee -a $LOG_FILE
python3 visualise.py --case_idx $CASE_NUM --vol $TEST_VOL --gt $TEST_GT --pred_liver $PRED_LIVER --pred_tumour $PRED_TUMOUR 2>&1 | tee -a $LOG_FILE

echo -e "\n=== Pipeline Complete ===" | tee -a $LOG_FILE
