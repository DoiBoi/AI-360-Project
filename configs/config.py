import random
import warnings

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
    warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")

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
TRAINING
------------------------------------------------------------------------
"""
# Paths
DATA_DIR = "./data/mini_mathwriting"  # folder with train/valid/test splits
FULL_DATA_DIR = "./data/mathwriting_full"
FULL = False                          # train on FULL_DATA_DIR; train.py --full / --no-full overrides this
OUT_DIR = "./checkpoints"             # vocab.txt, best.pt and last.pt are saved in OUT_DIR/<model>/
RESUME = False                       # continue training from OUT_DIR/<model>/last.pt

# Data
MAX_HEIGHT = 256    # larger images are downscaled to fit
MAX_WIDTH = 1024
NORMALIZE = True    # standardize pixels with train mean/std
SCALE_AUG = (0.7, 1.4)  # random resize range for train images. None to disable. (0.7, 1.4) is the range used in CoMER paper.
NUM_WORKERS = 2 # DataLoader workers for train/valid/test. 0 = main process (debugging)

# Optimization
EPOCHS = 10
BATCH_SIZE = 12
LR = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0

# LR schedule: cut LR when valid loss stops improving
LR_FACTOR = 0.1     # multiply LR by this on each plateau
LR_PATIENCE = 5     # epochs without improvement before cutting
MIN_LR = 1e-6

"""
------------------------------------------------------------------------
MODEL
------------------------------------------------------------------------
"""
MODEL = "hybrid"      # "densenet", "hybrid"
D_MODEL = 256           # feature size shared by encoder and decoder

# DenseNet backbone (densenet + hybrid)
GROWTH_RATE = 24        # channels added by each dense layer
DENSE_LAYERS = 16       # layers per dense block
REDUCTION = 0.5         # channel compression in transition layers
ENC_DROPOUT = 0.2

# Transformer encoder (hybrid only)
ENC_HEADS = 8
ENC_LAYERS = 3

# Decoder (densenet + hybrid)
DEC_HEADS = 8
DEC_LAYERS = 3
DEC_DROPOUT = 0.1
MAX_LEN = 512           # longest token sequence the positional encoding supports

# From fine-tuning
LR = 9.5e-5
WEIGHT_DECAY = 4.8e-4
LABEL_SMOOTHING = 0.07
ENC_DROPOUT = 0.16
DEC_DROPOUT = 0.19
BATCH_SIZE = 12