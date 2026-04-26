import glob
import os
from datetime import datetime

import torch


def find_latest_checkpoint(checkpoint_dir):
    if not os.path.exists(checkpoint_dir):
        return None
    files = glob.glob(os.path.join(checkpoint_dir, "ckpt_*_epoch_*.pth"))
    if not files:
        return None

    def extract_epoch(p):
        try:
            return int(p.split("_epoch_")[-1].split(".")[0])
        except ValueError:
            return -1

    files.sort(key=extract_epoch)
    return files[-1]


def find_checkpoint(checkpoint_dir, epoch=None):
    if not os.path.exists(checkpoint_dir):
        return None
    files = glob.glob(os.path.join(checkpoint_dir, "ckpt_*_epoch_*.pth"))
    if not files:
        return None

    def extract_epoch(p):
        try:
            return int(p.split("_epoch_")[-1].split(".")[0])
        except ValueError:
            return -1

    epoch_map = {extract_epoch(f): f for f in files if extract_epoch(f) >= 0}
    if not epoch_map:
        return None

    if epoch is not None:
        return epoch_map.get(epoch)

    return epoch_map[max(epoch_map)]


def cleanup_checkpoints(checkpoint_dir, current_epoch, total_epochs, max_keep=10):
    bucket_size = max(1, total_epochs // max_keep)
    buckets = {}

    for f in os.listdir(checkpoint_dir):
        if not (f.startswith("ckpt_") and f.endswith(".pth")):
            continue
        try:
            epoch = int(f.split("epoch_")[1].split(".")[0])
        except Exception:
            continue
        bucket_id = min((epoch - 1) // bucket_size, max_keep - 1)
        if bucket_id not in buckets or epoch > buckets[bucket_id][0]:
            buckets[bucket_id] = (epoch, f)

    if not buckets:
        return

    keep_files = {f for _, f in buckets.values()}
    for f in os.listdir(checkpoint_dir):
        if f.startswith("ckpt_") and f.endswith(".pth") and f not in keep_files:
            try:
                os.remove(os.path.join(checkpoint_dir, f))
            except Exception as e:
                print(f"Failed to delete {f}: {e}")


def save_checkpoint(G, D, opt_G, opt_D, epoch, checkpoint_dir, total_epochs):
    os.makedirs(checkpoint_dir, exist_ok=True)

    def get_state(model):
        if isinstance(model, torch.nn.DataParallel):
            return model.module.state_dict()
        return model.state_dict()

    state = {
        "epoch": epoch,
        "G_state_dict":     get_state(G),
        "D_state_dict":     get_state(D),
        "opt_G_state_dict": opt_G.state_dict(),
        "opt_D_state_dict": opt_D.state_dict(),
    }

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M")
    final_path = os.path.join(checkpoint_dir, f"ckpt_{timestamp}_epoch_{epoch:04d}.pth")
    tmp_path   = final_path + ".tmp"

    torch.save(state, tmp_path)
    os.replace(tmp_path, final_path)
    print(f"Checkpoint saved: {final_path}")

    cleanup_checkpoints(checkpoint_dir, epoch, total_epochs, max_keep=10)
