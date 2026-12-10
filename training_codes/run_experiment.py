# run_experiment.py
import os
import json
import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

import image_data_loader
import lightdehazeNet

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)


def save_json_safe(path, data):
    # Convert numpy types to Python float
    clean_data = []
    for x in data:
        if x is None:
            clean_data.append(None)
        else:
            clean_data.append(float(x))   # <-- convert float32 → float
    with open(path, "w") as f:
        json.dump(clean_data, f)


def maybe_get_module_state(net):
    # If wrapped in DataParallel, the actual module is at .module
    return net.module.state_dict() if hasattr(net, "module") else net.state_dict()


def maybe_get_module_parameters(net):
    return net.module.parameters() if hasattr(net, "module") else net.parameters()


def train(args):

    # --- prepare output folders ---
    os.makedirs("trained_weights", exist_ok=True)
    os.makedirs("training_data_captures", exist_ok=True)

    # --- model setup ---
    ld_net = lightdehazeNet.LightDehaze_Net()
    ld_net.apply(weights_init)

    # wrap for multiple GPUs (will work with single GPU too)
    ld_net = nn.DataParallel(ld_net)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ld_net = ld_net.to(device)
    ld_net.train()

    # --- data loaders (expects the loader to use the given paths) ---
    training_data = image_data_loader.hazy_data_loader(args["train_original"],
                                                      args["train_hazy"],
                                                      mode='train')
    validation_data = image_data_loader.hazy_data_loader(args["train_original"],
                                                        args["train_hazy"],
                                                        mode='val')

    training_data_loader = torch.utils.data.DataLoader(training_data,
                                                       batch_size=int(args.get("batch_size", 16)),
                                                       shuffle=True, num_workers=4, pin_memory=True)
    validation_data_loader = torch.utils.data.DataLoader(validation_data,
                                                         batch_size=int(args.get("batch_size", 16)),
                                                         shuffle=False, num_workers=4, pin_memory=True)

    # --- loss & optimizer ---
    criterion = nn.MSELoss().to(device)
    optimizer = optim.Adam(maybe_get_module_parameters(ld_net), lr=float(args["learning_rate"]), weight_decay=1e-4)

    # --- logging lists ---
    train_losses = []
    val_losses = []
    train_psnr = []
    train_ssim = []
    val_psnr = []
    val_ssim = []

    num_of_epochs = int(args["epochs"])
    print(f"Starting training for {num_of_epochs} epochs on device: {device}")

    for epoch in range(num_of_epochs):
        epoch_start = time.time()

        # =============== TRAIN ===============
        ld_net.train()
        for iteration, (hazefree_image, hazy_image) in enumerate(training_data_loader):
            hazefree_image = hazefree_image.to(device)
            hazy_image = hazy_image.to(device)

            optimizer.zero_grad()
            dehaze_image = ld_net(hazy_image)

            loss = criterion(dehaze_image, hazefree_image)
            loss.backward()

            # clip grads (use module parameters if DataParallel)
            torch.nn.utils.clip_grad_norm_(maybe_get_module_parameters(ld_net), 0.1)
            optimizer.step()

            train_losses.append(loss.item())

            # compute PSNR/SSIM on the first sample in the batch (keeps mem/time low)
            try:
                clean_np = hazefree_image[0].detach().cpu().permute(1, 2, 0).numpy()
                out_np = dehaze_image[0].detach().cpu().permute(1, 2, 0).numpy()
                clean_np = np.clip(clean_np, 0, 1)
                out_np = np.clip(out_np, 0, 1)

                train_psnr.append(psnr(clean_np, out_np, data_range=1.0))
                train_ssim.append(ssim(clean_np, out_np, channel_axis=2, data_range=1.0))
            except Exception:
                # In rare shape/channel cases, skip metric
                train_psnr.append(None)
                train_ssim.append(None)

            if (iteration % 10) == 0:
                print(f"Epoch [{epoch+1}/{num_of_epochs}] Iter [{iteration}] - Loss: {loss.item():.6f}")

            # if (iteration % 200) == 0:
            #     # Save intermediate checkpoint
            #     ckpt_name = f"trained_weights/Epoch{epoch}_Iter{iteration}.pth"
            #     torch.save(maybe_get_module_state(ld_net), ckpt_name)
            #     print(f"Saved checkpoint: {ckpt_name}")

        # =============== VALIDATION ===============
        ld_net.eval()
        with torch.no_grad():
            for iter_val, (hazefree_image, hazy_image) in enumerate(validation_data_loader, start=1):
                hazefree_image = hazefree_image.to(device)
                hazy_image = hazy_image.to(device)

                dehaze_image = ld_net(hazy_image)
                val_loss = criterion(dehaze_image, hazefree_image)
                val_losses.append(val_loss.item())

                # compute PSNR/SSIM for first sample in batch
                try:
                    clean_np = hazefree_image[0].detach().cpu().permute(1, 2, 0).numpy()
                    out_np = dehaze_image[0].detach().cpu().permute(1, 2, 0).numpy()
                    clean_np = np.clip(clean_np, 0, 1)
                    out_np = np.clip(out_np, 0, 1)

                    val_psnr.append(psnr(clean_np, out_np, data_range=1.0))
                    val_ssim.append(ssim(clean_np, out_np, channel_axis=2, data_range=1.0))
                except Exception:
                    val_psnr.append(None)
                    val_ssim.append(None)

                # save sample visualizations (first few only to save space)
                if iter_val <= 5:
                    img_out = torch.cat((hazy_image, dehaze_image, hazefree_image), 0)
                    torchvision.utils.save_image(img_out, f"training_data_captures/epoch{epoch+1}_val{iter_val}.jpg")

        # =============== END OF EPOCH: save & log ===============
        # main checkpoint (use module state if DataParallel)
        if (epoch + 1) % 5 == 0:     # epoch+1 because epoch starts from 0
            ckpt_name = f"trained_weights/Epoch{epoch+1}.pth"
            torch.save(maybe_get_module_state(ld_net), ckpt_name)
            print(f"Checkpoint saved at end of epoch {epoch+1}: {ckpt_name}")

        # Save metrics to JSON
        save_json_safe("training_losses.json", train_losses)
        save_json_safe("validation_losses.json", val_losses)
        save_json_safe("train_psnr.json", train_psnr)
        save_json_safe("train_ssim.json", train_ssim)
        save_json_safe("val_psnr.json", val_psnr)
        save_json_safe("val_ssim.json", val_ssim)

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1} finished in {epoch_time:.1f}s. TrainLoss(last): {train_losses[-1]:.6f}, ValLoss(last): {val_losses[-1]:.6f}")

    print("Training complete. Final checkpoints and metric JSON files are in the current working dir.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-th", "--train_hazy", required=True, help="path to hazy training images (folder)")
    ap.add_argument("-to", "--train_original", required=True, help="path to original training images (folder)")
    ap.add_argument("-e", "--epochs", required=True, help="number of epochs for training")
    ap.add_argument("-lr", "--learning_rate", required=True, help="learning rate for training")
    ap.add_argument("-b", "--batch_size", required=False, default=8, help="batch size (optional)")
    args = vars(ap.parse_args())

    train(args)
