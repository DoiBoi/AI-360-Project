from random import random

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
def cuda_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        raise ValueError("This is a CPU runtime. Configure your runtime type for GPU computation!")

    return device

