import csv
import os


def log_training_losses(epoch, avg_G, avg_D, avg_G_l1, avg_perceptual_loss, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "training_losses.csv")
    mode = "w" if epoch == 1 else "a"
    with open(csv_path, mode=mode, newline="") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow(["epoch", "loss_G", "loss_D", "avg_G_l1", "avg_perceptual_loss"])
        writer.writerow([epoch, avg_G, avg_D, avg_G_l1, avg_perceptual_loss])


def log_validation_losses(epoch, val_G, val_D, val_G_l1, val_perceptual_loss, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "validation_losses.csv")
    mode = "w" if epoch == 1 else "a"
    with open(csv_path, mode=mode, newline="") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow(["epoch", "val_loss_G", "val_loss_D", "val_G_l1", "val_perceptual_loss"])
        writer.writerow([epoch, val_G, val_D, val_G_l1, val_perceptual_loss])


def log_epoch_losses(epoch, avg_G_adv, avg_D, avg_G_l1, avg_G_total,
                     val_G_adv, val_G_l1, val_G_total, val_D, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "training_val_losses.csv")
    mode = "w" if epoch == 1 else "a"
    with open(csv_path, mode=mode, newline="") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow([
                "epoch",
                "train_G_adv", "train_G_l1", "train_G_total", "train_D",
                "val_G_adv", "val_G_l1", "val_G_total", "val_D",
            ])
        writer.writerow([
            epoch,
            avg_G_adv, avg_G_l1, avg_G_total, avg_D,
            val_G_adv, val_G_l1, val_G_total, val_D,
        ])


def log_validation_metrics(epoch, avg_lpips, avg_ssim, avg_id, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "validation_metrics.csv")
    mode = "w" if epoch == 1 else "a"
    with open(csv_path, mode=mode, newline="") as f:
        writer = csv.writer(f)
        if mode == "w":
            writer.writerow(["epoch", "val_lpips", "val_ssim", "val_id_sim"])
        writer.writerow([epoch, f"{avg_lpips:.6f}", f"{avg_ssim:.6f}", f"{avg_id:.6f}"])
