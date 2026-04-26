import numpy as np
import torch
import torch.nn as nn
from torchvision.models import vgg19


def build_perceptual_loss(device: str):
    vgg = vgg19(pretrained=True).features[:18].eval().to(device)
    for p in vgg.parameters():
        p.requires_grad = False

    def perceptual_loss(fake, real):
        return nn.functional.l1_loss(vgg(fake), vgg(real))

    return perceptual_loss


def compute_batch_metrics(fake, real, lpips_model, face_app):
    fake_01 = (fake + 1) / 2.0
    real_01 = (real + 1) / 2.0

    import piq
    lpips_val = lpips_model(fake, real).mean().item()
    ssim_val  = piq.ssim(fake_01, real_01, data_range=1.0).item()

    id_vals = []
    fake_np_batch = ((fake.permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).astype(np.uint8)
    real_np_batch = ((real.permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).astype(np.uint8)

    for i in range(fake_np_batch.shape[0]):
        emb1 = face_app.get(fake_np_batch[i])
        emb2 = face_app.get(real_np_batch[i])
        if len(emb1) > 0 and len(emb2) > 0:
            id_vals.append(np.dot(emb1[0].normed_embedding, emb2[0].normed_embedding))

    avg_id_batch = np.mean(id_vals) if id_vals else None
    return lpips_val, ssim_val, avg_id_batch
