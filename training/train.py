from __future__ import annotations

import os
import random
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
from tqdm import tqdm

from .checkpointing import find_latest_checkpoint, save_checkpoint
from .config import Config
from .dataset import create_all_dataloaders
from .logging_utils import (
    log_epoch_losses,
    log_training_losses,
    log_validation_losses,
    log_validation_metrics,
)
from .losses import build_perceptual_loss, compute_batch_metrics
from .model import Discriminator, Generator, weights_init

cfg = Config()


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Optimizer factory
# ---------------------------------------------------------------------------

def get_optimizer(name: str, params, lr: float, beta1: float, beta2: float, model_type: str):
    name       = name.lower()
    model_type = model_type.upper()

    weight_decay = {
        ("adam",  "G"): 0,
        ("adam",  "D"): 0,
        ("adamw", "G"): 1e-2,
        ("adamw", "D"): 1e-2,
        ("lion",  "G"): 1e-1,
        ("lion",  "D"): 1e-2,
        ("sgd",   "G"): 1e-4,
        ("sgd",   "D"): 1e-4,
    }[(name, model_type)]

    if name == "adam":
        return optim.Adam(params, lr=lr, betas=(beta1, beta2))
    elif name == "adamw":
        return optim.AdamW(params, lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)
    elif name == "lion":
        from lion_pytorch import Lion
        return Lion(params, lr=lr / 10, betas=(cfg.lion_beta1, cfg.lion_beta2), weight_decay=weight_decay)
    elif name == "sgd":
        return optim.SGD(params, lr=lr, momentum=beta1, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: '{name}'")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

_fixed_sample = None
KERNEL_ROOT = "."


def save_validation_samples(G, cfg, device, epoch):
    global _fixed_sample
    fixed_person, fixed_cloth, fixed_person_placeholder, fixed_dense_pose = _fixed_sample

    def denorm(t):
        return (t * 0.5 + 0.5).clamp(0, 1)

    with torch.no_grad():
        generated = G(fixed_person_placeholder, fixed_cloth, fixed_dense_pose)

    grid = torch.cat([
        torch.stack([denorm(p), denorm(c), denorm(g)], dim=0)
        for p, c, g in zip(fixed_person, fixed_cloth, generated)
    ], dim=0)

    save_path = os.path.join(cfg.output_dir, f"epoch_{epoch:04d}.png")
    save_image(grid, save_path, nrow=4)
    print(f"  → Saved sample grid to {save_path}")


@torch.no_grad()
def evaluate_on_validation(G, D, val_loader, criterion_adv, criterion_l1,
                           cfg, device, epoch, perceptual_loss_fn, lpips_model, face_app):
    global _fixed_sample

    if _fixed_sample is None:
        target_n = 10
        persons, cloths, placeholders, poses = [], [], [], []
        for batch in val_loader:
            person, cloth, pp, dp = batch
            persons.append(person); cloths.append(cloth)
            placeholders.append(pp); poses.append(dp)
            if sum(x.size(0) for x in persons) >= target_n:
                break
        _fixed_sample = (
            torch.cat(persons,      dim=0)[:target_n].to(device),
            torch.cat(cloths,       dim=0)[:target_n].to(device),
            torch.cat(placeholders, dim=0)[:target_n].to(device),
            torch.cat(poses,        dim=0)[:target_n].to(device),
        )

    G.eval(); D.eval()

    total_val_G_adv = total_val_G_l1 = total_val_G_total = total_val_D = 0.0
    num_batches = 0
    batch_metrics = {"lpips": [], "ssim": [], "id": []}

    fid_dir  = os.path.join(KERNEL_ROOT, f"fid_epoch_{epoch}")
    fake_dir = os.path.join(fid_dir, "fake")
    real_dir = os.path.join(fid_dir, "real")
    os.makedirs(fake_dir, exist_ok=True)
    os.makedirs(real_dir, exist_ok=True)
    MAX_FID_IMAGES = 2000
    fid_count = 0

    for person, cloth, person_placeholder, dense_pose in val_loader:
        person             = person.to(device)
        cloth              = cloth.to(device)
        person_placeholder = person_placeholder.to(device)
        dense_pose         = dense_pose.to(device)
        real = person

        fake      = G(person_placeholder, cloth, dense_pose)
        pred_real = D(person_placeholder, cloth, dense_pose, real)
        pred_fake = D(person_placeholder, cloth, dense_pose, fake)

        loss_D = 0.5 * (
            criterion_adv(pred_real, torch.ones_like(pred_real)) +
            criterion_adv(pred_fake, torch.zeros_like(pred_fake))
        )
        loss_G_adv   = criterion_adv(pred_fake, torch.ones_like(pred_fake))
        loss_G_l1    = criterion_l1(fake, real) * cfg.lambda_l1
        loss_G_total = loss_G_adv + loss_G_l1

        total_val_G_adv   += loss_G_adv.item()
        total_val_G_l1    += loss_G_l1.item()
        total_val_G_total += loss_G_total.item()
        total_val_D       += loss_D.item()

        lpips_val, ssim_val, id_val = compute_batch_metrics(fake, person, lpips_model, face_app)
        batch_metrics["lpips"].append(lpips_val)
        batch_metrics["ssim"].append(ssim_val)
        if id_val is not None:
            batch_metrics["id"].append(id_val)

        if fid_count < MAX_FID_IMAGES:
            for j in range(fake.size(0)):
                if fid_count < MAX_FID_IMAGES:
                    save_image((fake[j] + 1) / 2.0,   os.path.join(fake_dir, f"{fid_count}.png"))
                    save_image((person[j] + 1) / 2.0, os.path.join(real_dir, f"{fid_count}.png"))
                    fid_count += 1

        num_batches += 1

    if epoch % cfg.save_every == 0 or epoch == 1:
        save_validation_samples(G, cfg, device, epoch)

    if num_batches == 0:
        return 0.0, 0.0, 0.0, 0.0

    avg_lpips = np.mean(batch_metrics["lpips"])
    avg_ssim  = np.mean(batch_metrics["ssim"])
    avg_id    = np.mean(batch_metrics["id"]) if batch_metrics["id"] else 0.0
    log_validation_metrics(epoch, avg_lpips, avg_ssim, avg_id, cfg.output_dir)

    try:
        from cleanfid import fid
        score_fid = fid.compute_fid(fake_dir, real_dir, mode="clean", device=device)
        print(f"Epoch {epoch} - FID Score: {score_fid:.2f}")
        import csv
        csv_path = os.path.join(cfg.output_dir, "fid_scores.csv")
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(["epoch", "fid_score"])
            writer.writerow([epoch, f"{score_fid:.4f}"])
    except Exception:
        pass

    shutil.rmtree(fid_dir, ignore_errors=True)

    return (
        total_val_G_adv   / num_batches,
        total_val_G_l1    / num_batches,
        total_val_G_total / num_batches,
        total_val_D       / num_batches,
    )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train():
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir,     exist_ok=True)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    device    = torch.device(cfg.device)
    gpu_count = torch.cuda.device_count()
    print(f"Using device: {device}  ({gpu_count} GPU(s))")

    train_loader, val_loader, _, _ = create_all_dataloaders(cfg)

    G = Generator(cfg)
    D = Discriminator(cfg)
    G.apply(weights_init)
    D.apply(weights_init)

    if gpu_count > 1:
        G = nn.DataParallel(G)
        D = nn.DataParallel(D)

    G.to(device)
    D.to(device)

    criterion_adv = nn.BCEWithLogitsLoss()
    criterion_l1  = nn.L1Loss()
    perceptual_loss_fn = build_perceptual_loss(cfg.device)

    import lpips as lpips_lib
    import insightface
    lpips_model = lpips_lib.LPIPS(net="alex").to(device).eval()
    face_app    = insightface.app.FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider"])
    face_app.prepare(ctx_id=0, det_size=(640, 640))

    opt_G = get_optimizer(cfg.optimizer, G.parameters(), cfg.lr_g, cfg.beta1, cfg.beta2, "G")
    opt_D = get_optimizer(cfg.optimizer, D.parameters(), cfg.lr_d, cfg.beta1, cfg.beta2, "D")

    start_epoch = 1
    latest_ckpt = find_latest_checkpoint(cfg.checkpoint_dir)
    if latest_ckpt:
        checkpoint = torch.load(latest_ckpt, map_location=device)
        if gpu_count > 1:
            G.module.load_state_dict(checkpoint["G_state_dict"])
            D.module.load_state_dict(checkpoint["D_state_dict"])
        else:
            G.load_state_dict(checkpoint["G_state_dict"])
            D.load_state_dict(checkpoint["D_state_dict"])
        opt_G.load_state_dict(checkpoint["opt_G_state_dict"])
        opt_D.load_state_dict(checkpoint["opt_D_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from epoch {start_epoch - 1}")

    print(f"Generator     params: {sum(p.numel() for p in G.parameters()):,}")
    print(f"Discriminator params: {sum(p.numel() for p in D.parameters()):,}")
    print(f"Dataset size        : {len(train_loader.dataset)}")
    print(f"Starting training for {cfg.num_epochs} epochs...\n")

    for epoch in range(start_epoch, cfg.num_epochs + 1):
        G.train(); D.train()
        total_loss_G = total_loss_D = total_loss_G_l1 = total_perceptual_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.num_epochs}")

        for person, cloth, person_placeholder, dense_pose in pbar:
            person             = person.to(device)
            cloth              = cloth.to(device)
            person_placeholder = person_placeholder.to(device)
            dense_pose         = dense_pose.to(device)
            real               = person

            # Discriminator step
            opt_D.zero_grad()
            fake       = G(person_placeholder, cloth, dense_pose).detach()
            pred_real  = D(person_placeholder, cloth, dense_pose, real)
            pred_fake  = D(person_placeholder, cloth, dense_pose, fake)
            loss_D     = 0.5 * (
                criterion_adv(pred_real, torch.ones_like(pred_real)) +
                criterion_adv(pred_fake, torch.zeros_like(pred_fake))
            )
            loss_D.backward()
            opt_D.step()

            # Generator step
            opt_G.zero_grad()
            fake       = G(person_placeholder, cloth, dense_pose)
            pred_fake  = D(person_placeholder, cloth, dense_pose, fake)
            loss_G_adv = criterion_adv(pred_fake, torch.ones_like(pred_fake))
            loss_G_l1  = criterion_l1(fake, real) * cfg.lambda_l1
            pl         = perceptual_loss_fn(fake, real) * 10
            loss_G     = loss_G_adv + loss_G_l1 + pl
            loss_G.backward()
            opt_G.step()

            total_loss_G         += loss_G_adv.item()
            total_loss_D         += loss_D.item()
            total_loss_G_l1      += loss_G_l1.item()
            total_perceptual_loss += pl.item()

            pbar.set_postfix({
                "D": f"{loss_D.item():.3f}",
                "G": f"{loss_G.item():.3f}",
                "G_adv": f"{loss_G_adv.item():.3f}",
                "G_l1": f"{loss_G_l1.item():.3f}",
            })

        avg_G   = total_loss_G / len(train_loader)
        avg_D   = total_loss_D / len(train_loader)
        avg_G_l1 = total_loss_G_l1 / len(train_loader)
        avg_pl   = total_perceptual_loss / len(train_loader)

        val_G_adv, val_G_l1, val_G_total, val_D = evaluate_on_validation(
            G, D, val_loader, criterion_adv, criterion_l1,
            cfg, device, epoch, perceptual_loss_fn, lpips_model, face_app,
        )

        print(
            f"\nEpoch {epoch} complete\n"
            f"Train -> G: {avg_G:.4f} | G_l1: {avg_G_l1:.4f} | D: {avg_D:.4f}\n"
            f"Val   -> G_adv: {val_G_adv:.4f} | G_l1: {val_G_l1:.4f} | G_total: {val_G_total:.4f} | D: {val_D:.4f}\n"
        )

        log_training_losses(epoch, avg_G, avg_D, avg_G_l1, avg_pl, cfg.output_dir)
        log_validation_losses(epoch, val_G_adv, val_D, val_G_l1, 0, cfg.output_dir)
        log_epoch_losses(epoch, avg_G, avg_D, avg_G_l1, avg_G + avg_G_l1,
                         val_G_adv, val_G_l1, val_G_total, val_D, cfg.output_dir)

        save_checkpoint(G, D, opt_G, opt_D, epoch, cfg.checkpoint_dir, cfg.num_epochs)

    print("Training complete.")


if __name__ == "__main__":
    train()
