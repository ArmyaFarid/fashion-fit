import os
import torch

DATA_PATH = os.getenv("DATA_PATH", "/kaggle/input/datasets/marquis03/high-resolution-viton-zalando-dataset")
PERSISTENT_PATH = os.getenv("PERSISTENT_PATH", "./")


class Config:
    description = "Base model training - spectral norm discriminator - lion optim"
    data_root   = DATA_PATH
    person_dir  = "train/image"
    cloth_dir   = "train/cloth"
    agnostic_dir    = "train/agnostic-v3.2"
    dense_pose_dir  = "train/image-densepose"
    output_dir      = os.path.join(PERSISTENT_PATH, "outputs")
    checkpoint_dir  = os.path.join(PERSISTENT_PATH, "checkpoints")

    # Image
    img_h, img_w = 256, 256
    in_channels  = 3 + 3 + 3       # agnostic(3) + cloth(3) + densepose(3)
    out_channels = 3

    train_ratio  = 0.8

    # Architecture
    ngf = 64
    ndf = 64

    # Training
    batch_size   = 8
    num_epochs   = 100
    lr_g         = 2e-4
    lr_d         = 2e-4 * 0.1
    beta1        = 0.5
    beta2        = 0.999
    lambda_l1    = 100.0
    save_every   = 1
    device       = "cuda" if torch.cuda.is_available() else "cpu"

    # Reproducibility
    seed         = 42
    train_split  = 0.8
    test_split   = 0.8
    num_workers  = 2

    # Test dirs
    test_person_dir    = "test/image"
    test_cloth_dir     = "test/cloth"
    test_agnostic_dir  = "test/agnostic-v3.2"
    test_dense_pose_dir = "test/image-densepose"

    # Optimizer
    optimizer  = "lion"     # adam | adamw | lion | sgd
    lion_beta1 = 0.95
    lion_beta2 = 0.98
