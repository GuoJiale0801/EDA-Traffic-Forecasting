import torch

from .stid_arch import STID


class PaperSTID(STID):
    def forward(self, batch, _laplacian=None):
        x = batch['X']
        weekday = x[..., 2:9].argmax(dim=-1, keepdim=True).to(x.dtype)
        history = torch.cat((x[..., :2], weekday / 7), dim=-1)
        return super().forward(history, None, None, None, self.training)
