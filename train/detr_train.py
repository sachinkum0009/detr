# %%
import os
import sys
import numpy as np
import torch
import supervision as sv

# %%
sys.path.append("..")
# %%
torch.cuda.is_available()
# %%
from models.detr import DeTr
# %%
model = DeTr()
# %%
model = model.compile()
# %%
# %%
