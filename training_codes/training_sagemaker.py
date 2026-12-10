# train_sagemaker.py

import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from image_data_loader import hazy_data_loader
from lightdehazeNet import LightDehaze_Net


def save_json_safe(path, data):
    clean_data = []
    for value in data:
        if value is None:
            clean_data.append(None)
        else:
            clean_data.append(float(value))

    with open(path, "w") as f:
        json.dump(clean_data, f)


def calculate_image_metrics(clean_image, output_image):
    clean_np = clean_image.detach().cpu().permute(1, 2, 0).numpy()
    output_np = output_image.detach().cpu().permute(1, 2, 0).numpy()

    clean_np = np.clip(clean_np, 0, 1)
    output_np = np.clip(output_np, 0, 1)

    return (
        psnr(clean_np, output_np, data_range=1.0),
        ssim(clean_np, output_np, channel_axis=2, data_range=1.0)
    )


def train(args):
    # ===== SageMaker input and output dirs =====
    # Training data channel root
    training_dir = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
    # Where to save the model artifacts (SageMaker will upload this to S3)
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    os.makedirs(model_dir, exist_ok=True)

    # Build full paths for clean & hazy images
    train_original_dir = os.path.join(training_dir, args.train_original_rel)
    train_hazy_dir = os.path.join(training_dir, args.train_hazy_rel)

    print("Training dir:", training_dir)
    print("Original images:", train_original_dir)
    print("Hazy images:", train_hazy_dir)
    print("Model dir:", model_dir)

    # ===== Dataset & Dataloader =====
    dataset = hazy_data_loader(
        hazefree_images_dir=train_original_dir,
        hazeeffected_images_dir=train_hazy_dir,
        mode='train'
    )
    validation_dataset = hazy_data_loader(
        hazefree_images_dir=train_original_dir,
        hazeeffected_images_dir=train_hazy_dir,
        mode='val'
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # ===== Model, loss, optimizer =====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LightDehaze_Net().to(device)

    criterion = nn.MSELoss()   # or whatever you use
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_losses = []
    validation_losses = []
    train_psnr = []
    train_ssim = []
    validation_psnr = []
    validation_ssim = []

    # ===== Training loop =====
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for i, (clean, hazy) in enumerate(dataloader):
            clean = clean.to(device)
            hazy = hazy.to(device)

            optimizer.zero_grad()
            outputs = model(hazy)   # model should output dehazed image
            loss = criterion(outputs, clean)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_losses.append(loss.item())

            try:
                batch_psnr, batch_ssim = calculate_image_metrics(clean[0], outputs[0])
                train_psnr.append(batch_psnr)
                train_ssim.append(batch_ssim)
            except Exception:
                train_psnr.append(None)
                train_ssim.append(None)

        avg_loss = running_loss / len(dataloader)
        model.eval()
        validation_running_loss = 0.0

        with torch.no_grad():
            for i, (clean, hazy) in enumerate(validation_dataloader):
                clean = clean.to(device)
                hazy = hazy.to(device)

                outputs = model(hazy)
                validation_loss = criterion(outputs, clean)

                validation_running_loss += validation_loss.item()
                validation_losses.append(validation_loss.item())

                try:
                    batch_psnr, batch_ssim = calculate_image_metrics(clean[0], outputs[0])
                    validation_psnr.append(batch_psnr)
                    validation_ssim.append(batch_ssim)
                except Exception:
                    validation_psnr.append(None)
                    validation_ssim.append(None)

        avg_validation_loss = validation_running_loss / len(validation_dataloader)

        save_json_safe(os.path.join(model_dir, "training_losses.json"), train_losses)
        save_json_safe(os.path.join(model_dir, "validation_losses.json"), validation_losses)
        save_json_safe(os.path.join(model_dir, "train_psnr.json"), train_psnr)
        save_json_safe(os.path.join(model_dir, "train_ssim.json"), train_ssim)
        save_json_safe(os.path.join(model_dir, "val_psnr.json"), validation_psnr)
        save_json_safe(os.path.join(model_dir, "val_ssim.json"), validation_ssim)

        print(
            f"Epoch [{epoch+1}/{args.epochs}] - "
            f"Train Loss: {avg_loss:.4f} - "
            f"Val Loss: {avg_validation_loss:.4f}"
        )

    # ===== Save trained weights =====
    model_path = os.path.join(model_dir, "model.pth")
    torch.save(model.state_dict(), model_path)
    print("Saved model to:", model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Hyperparameters passed from SageMaker
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)

    # Relative paths inside the training channel
    parser.add_argument(
        "--train_original_rel",
        type=str,
        default="GT"
    )
    parser.add_argument(
        "--train_hazy_rel",
        type=str,
        default="hazy"
    )

    args = parser.parse_args()
    train(args)
