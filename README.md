# Image Dehazing on AWS (Light-DehazeNet)

Single-image dehazing with **Light-DehazeNet** (Ullah et al., IEEE TIP 2021), a lightweight CNN. The model is trained on **RESIDE-6K** with **AWS SageMaker** and served through a **Streamlit** web app packaged as a Docker image.

Hazy images lose contrast and colour. Given one hazy photo, the model predicts a clean, haze-free version.

## System architecture

```mermaid
flowchart LR
    subgraph Train["Training (SageMaker)"]
        S3D[(S3<br/>RESIDE-6K train GT + hazy)] --> TJ[Training job<br/>ml.g4dn.xlarge GPU<br/>PyTorch 2.3]
        TJ --> S3M[(S3<br/>model.tar.gz)]
    end
    subgraph Serve["Serving (ap-south-1)"]
        S3M -->|repackage with inference.py| EP[SageMaker real-time endpoint<br/>ml.m5.large CPU]
        ECR[(ECR<br/>dehaze-app image)] --> FG[ECS Fargate task<br/>Streamlit app :8501]
        FG -->|boto3 InvokeEndpoint<br/>via IAM task role| EP
    end
    U[User browser] -->|upload hazy image| FG
```

1. **Data**: RESIDE-6K hazy/clear pairs are uploaded to S3.
2. **Training**: a SageMaker job pulls the PyTorch GPU container, mounts the S3 data as the `training` channel and runs `training_sagemaker.py`. It writes `model.pth` plus loss/PSNR/SSIM JSON files to S3.
3. **Model serving**: `model.pth` is repackaged with a custom `inference.py` (`deployment_code/sagemaker_endpoint/`) and deployed as a real-time SageMaker endpoint on one CPU instance (the model is tiny, so no GPU is needed).
4. **App**: the Streamlit app in `deployment_code/` is built into a Docker image, pushed to ECR and run on ECS Fargate (1 vCPU / 3 GB, port 8501). It resizes the upload (max 1600 px, to stay under the 6 MB payload limit) and calls the endpoint with boto3. The Fargate task authenticates through an IAM task role limited to `sagemaker:InvokeEndpoint` on that one endpoint, so no AWS keys are stored in the container. The security group exposes port 8501 to a single IP only.
5. **Cost control**: the endpoint and Fargate task are billed hourly, so both are deleted/stopped when not in use. The endpoint config and ECR image are kept, and the stack can be brought back in about 10-15 minutes.

The app can also run the model locally from `.pth` weights, without AWS.

## Model

`training_codes/lightdehazeNet.py` defines `LightDehaze_Net`: 8 convolution layers with ReLU and no pooling, so it accepts any image size. It has about 30K parameters, so the weights file is only about 126 KB.

| Layer | Input ch | Output ch | Kernel |
|---|---|---|---|
| conv1 | 3 | 8 | 1x1 |
| conv2 | 8 | 8 | 3x3 |
| conv3 | 8 | 8 | 5x5 |
| conv4 | 16 (conv1 + conv3) | 16 | 7x7 |
| conv5 | 16 | 16 | 3x3 |
| conv6 | 16 | 16 | 3x3 |
| conv7 | 32 (conv4 + conv6) | 32 | 3x3 |
| conv8 | 56 (conv2 + conv5 + conv7) | 3 | 3x3 |

Skip connections concatenate earlier feature maps (conv1+conv3, conv4+conv6, conv2+conv5+conv7).

Instead of predicting the clean image directly, the network predicts a single map `K(x)` (the output of conv8) and applies the reformulated atmospheric scattering model:

```
J(x) = ReLU( K(x) * I(x) - K(x) + 1 )
```

`I(x)` is the hazy input and `J(x)` the dehazed output. `K(x)` combines the transmission map and the atmospheric light into one learned term, which is what keeps the network small and fast.

## Training

| Item | Value |
|---|---|
| Dataset | RESIDE-6K: 6000 training pairs, 1000 test pairs (`GT/` and `hazy/`, matching file names) |
| Split | 90/10 random split of the training pairs: 5400 train, 600 validation |
| Preprocessing | Resize to 480x640 (PIL, Lanczos), scale to [0, 1] |
| Loss | MSE between dehazed output and ground truth |
| Optimizer | Adam, learning rate 1e-4 |
| Batch size / epochs | 8 / 30 |
| Hardware | SageMaker `ml.g4dn.xlarge` (about 7.5 minutes per epoch) |
| Logged metrics | Train/validation loss, PSNR and SSIM (scikit-image) every epoch |

Two training entry points exist:
- `training_codes/sagemaker_source/training_sagemaker.py`: the SageMaker job (saves `model.pth` and metric JSONs to `SM_MODEL_DIR`).
- `training_codes/run_experiment.py`: local training with gradient clipping, checkpoints every 5 epochs and sample before/after images.

PSNR and SSIM are computed on the first image of each batch, to keep the training loop fast.

## Results

Validation metrics from the 30-epoch SageMaker run (600 held-out images from the 90/10 split, averaged over the validation batches of each epoch; PSNR/SSIM are computed on the first image of each batch):

| Epoch | Train loss (MSE) | Val loss (MSE) | Val PSNR (dB) | Val SSIM |
|---|---|---|---|---|
| 1 | 0.0371 | 0.0214 | 18.68 | 0.811 |
| 8 | 0.0170 | 0.0184 | 20.27 | 0.838 |
| 16 | 0.0163 | 0.0176 | 20.35 | 0.833 |
| 30 | 0.0157 | 0.0172 | 20.61 | 0.836 |

- Learning is fast in the first 8 epochs. After roughly epoch 14-16 validation loss flattens (0.0172-0.0184), while training loss keeps creeping down. This is mild overfitting, and later epochs add little.
- Only the final model is saved (no per-epoch checkpoints).
- Qualitatively, outputs are visibly less hazy but tend to be darker overall, with some shadow detail lost in trees and buildings.

### Test-set results

Final `model.pth` (epoch 30) on all 1000 RESIDE-6K test images, resized to 480x640, full-image PSNR/SSIM:

| | PSNR (dB) | SSIM |
|---|---|---|
| Hazy input (no dehazing) | 13.96 | 0.750 |
| Light-DehazeNet (ours) | 20.77 | 0.856 |

The model gains about 6.8 dB PSNR and 0.106 SSIM over the untouched hazy images. Test PSNR (20.77) is close to the validation PSNR (20.6), so there is no sign of a train/test gap. Per-image scores and sample images come from `evaluate.py` (below).

### Sample outputs

Each image shows, left to right: **hazy input | Light-DehazeNet output | ground truth** (test-set images, 480x640 each). More are in `results/samples/`; per-image scores are in `results/per_image.csv` and the summary in `results/summary.json`.

![0001](results/samples/0001_0.8_0.2_hazy_dehazed_gt.jpg)
![0004](results/samples/0004_0.9_0.12_hazy_dehazed_gt.jpg)
![0007](results/samples/0007_0.9_0.16_hazy_dehazed_gt.jpg)
![0010](results/samples/0010_0.95_0.16_hazy_dehazed_gt.jpg)

The model removes most of the haze and restores colour and contrast (first image). Known weaknesses visible here: outputs can be darker than the ground truth, and there are slight halos around some object edges (for example the person and dogs in the third image).

### Evaluate on the test set

```bash
cd training_codes
python3 evaluate.py --weights <model.pth> --hazy <RESIDE-6K/test/hazy> --gt <RESIDE-6K/test/GT>
```

PSNR and SSIM are computed in PyTorch (NumPy-based SSIM gave invalid values on Python 3.14 with NumPy 1.26, so Python 3.11/3.12 is recommended). This reports mean PSNR/SSIM of the dehazed output and of the raw hazy input (baseline), and saves per-image scores and sample strips to `eval_results/`.

## Repository layout

```
training_codes/
  lightdehazeNet.py          model definition
  image_data_loader.py       paired GT/hazy dataset + 90/10 split
  run_experiment.py          local training script
  training_sagemaker.py      SageMaker training script
  launch_smoke_test.py       1-epoch SageMaker test job
  launch_full_training.py    30-epoch SageMaker job
  evaluate.py                PSNR/SSIM on the test set
  sagemaker_source/          exactly what gets uploaded to SageMaker
results/                     evaluation output: sample images, per-image scores, summary
deployment_code/
  app.py                     Streamlit app (local model or SageMaker endpoint)
  DockerFile, requirements.txt
  sagemaker_endpoint/        inference.py used by the SageMaker endpoint
```

## How to run

### Train on SageMaker (SDK v3)

1. Upload `RESIDE-6K/train/{GT,hazy}` to `s3://<your-bucket>/reside-6k/train/`.
2. Create a SageMaker execution role (trust `sagemaker.amazonaws.com`, with SageMaker and S3 access).
3. Edit `ROLE_ARN` and `BUCKET` at the top of the launch scripts.
4. Run the smoke test, then the full job:
   ```bash
   cd training_codes
   python3 -u launch_smoke_test.py
   python3 -u launch_full_training.py
   ```
5. Check progress with `aws sagemaker describe-training-job --training-job-name <name>`. Weights land in `s3://<your-bucket>/output/<job-name>/output/model.tar.gz`.

Notes from running it:
- Keep NumPy below 2 in `sagemaker_source/requirements.txt`. Letting pip upgrade it breaks the container's PyTorch 2.3.
- `source_dir` must be the small `sagemaker_source/` folder, not a folder containing a virtualenv.
- A job can sit in `Pending` for 30 minutes or more while a GPU instance is found. This is not billed.

### Run the app locally

```bash
cd deployment_code
pip install -r requirements.txt
streamlit run app.py
```

Place trained weights in `deployment_code/trained_weights/` (`Epoch30.pth`, `trained_LDNet_final.pth`). The app also expects an `exp.html` file for its model-visualization tab. Weights and datasets are not stored in git.

### Docker

```bash
cd deployment_code
docker build -f DockerFile -t dehaze-app .
docker run -p 8501:8501 dehaze-app
```

## Reference

H. Ullah, K. Muhammad, M. Irfan, S. Anwar, M. Sajjad, A. Imran, V. Albuquerque, "Light-DehazeNet: A Novel Lightweight CNN Architecture for Single Image Dehazing", IEEE Trans. Image Process., vol. 30, 2021.
