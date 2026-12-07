import random

import numpy as np
import torch

""" 
------------------------------------------------------------------------
SEED
------------------------------------------------------------------------
"""
SEED = 42

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

""" 
------------------------------------------------------------------------
DEVICE
------------------------------------------------------------------------
"""
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple GPU
        return torch.device("mps")
    return torch.device("cpu")

""" 
------------------------------------------------------------------------
MODEL
------------------------------------------------------------------------
"""
# Temporary skeleton
class ModelConfig:
    in_channels: int
    num_classes: int
    img_size: int
    cnn_channels: tuple
    embed_dim: int
    num_heads: int
    num_layers: int
    mlp_ratio: float
    dropout: float
