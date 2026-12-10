# Image Dehazing on AWS (Light-DehazeNet)

Single-image dehazing with Light-DehazeNet (Ullah et al., IEEE TIP 2021), trained on RESIDE-6K with AWS SageMaker and served through a Streamlit app.

## Layout

- `training_codes/` - model, data loader, local training (`run_experiment.py`) and SageMaker launchers.
  - `sagemaker_source/` - the folder uploaded to SageMaker (training script, model, loader, `requirements.txt`).
  - `launch_smoke_test.py` - 1-epoch test job. `launch_full_training.py` - 30-epoch job.
- `deployment_code/` - Streamlit app (`app.py`), `DockerFile`, `requirements.txt`.

## Train on SageMaker (SDK v3)

1. Upload `RESIDE-6K/train/{GT,hazy}` to `s3://<your-bucket>/reside-6k/train/`.
2. Edit `ROLE_ARN` and `BUCKET` at the top of the launch scripts.
3. `cd training_codes && python3 -u launch_smoke_test.py`, then `launch_full_training.py`.

The container's NumPy must stay on 1.x (see `sagemaker_source/requirements.txt`).

## Run the app

    cd deployment_code
    pip install -r requirements.txt
    streamlit run app.py

Put trained weights in `deployment_code/trained_weights/` (`Epoch30.pth`, `trained_LDNet_final.pth`). Weights and datasets are not stored in git. `app.py` also expects an `exp.html` for the visualization tab.
