# Image Dehazing on AWS (Light-DehazeNet)

Single-image dehazing with **Light-DehazeNet** (Ullah et al., IEEE TIP 2021), a lightweight CNN. The model is trained on **RESIDE-6K** with **AWS SageMaker** and served through a **Streamlit** web app packaged as a Docker image.

Hazy images lose contrast and colour. Given one hazy photo, the model predicts a clean, haze-free version.

## System architecture

```mermaid
flowchart LR
    subgraph Local["Developer machine"]
        D[RESIDE-6K<br/>6000 train pairs] -->|aws s3 sync| S3
        L[launch_full_training.py<br/>SageMaker SDK v3] -->|CreateTrainingJob| SM
    end
    subgraph AWS["AWS (ap-south-1)"]
        S3[(S3 bucket<br/>reside-6k/train/GT + hazy)]
        SM[SageMaker Training Job<br/>ml.g4dn.xlarge, 1x T4 GPU<br/>PyTorch 2.3 container]
        OUT[(S3 output<br/>model.tar.gz)]
        S3 -->|training channel| SM
        SM -->|model.pth + metrics| OUT
    end
    OUT -->|download weights| W[trained_weights/*.pth]
    W --> APP[Streamlit app<br/>Docker image]
    APP -->|push| ECR[(Amazon ECR)]
    ECR -->|deploy| ECS[ECS Fargate<br/>port 8501]
    U[User browser] -->|upload hazy image| ECS
```

1. **Data**: RESIDE-6K hazy/clear pairs are uploaded to S3.
2. **Training**: a SageMaker job pulls the PyTorch GPU container, installs `sagemaker_source/requirements.txt`, mounts the S3 data as the `training` channel and runs `training_sagemaker.py`.
3. **Artifacts**: the job writes `model.pth` and loss/PSNR/SSIM JSON files to S3.
4. **Serving**: `deployment_code/` loads the weights into a CPU-only Streamlit app. The container is built from `DockerFile`, pushed to ECR and run on ECS Fargate (1 vCPU / 3 GB, port 8501).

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

## Repository layout

```
training_codes/
  lightdehazeNet.py          model definition
  image_data_loader.py       paired GT/hazy dataset + 90/10 split
  run_experiment.py          local training script
  training_sagemaker.py      SageMaker training script
  launch_smoke_test.py       1-epoch SageMaker test job
  launch_full_training.py    30-epoch SageMaker job
  sagemaker_source/          exactly what gets uploaded to SageMaker
deployment_code/
  app.py                     Streamlit app
  DockerFile, requirements.txt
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
