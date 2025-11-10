"""
DeTR (Detetion Transfromer)
"""

import torch
from torch import nn
from huggingface_hub import PyTorchModelHubMixin


class DeTr(
    nn.Module, PyTorchModelHubMixin, repo_url="https://github.com/sachinkum0009/detr"
):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x
