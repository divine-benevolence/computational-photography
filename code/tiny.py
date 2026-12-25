"""A denoiser with 41,676 numbers, small enough to be trained on a processor in two minutes."""
import torch
from torch import nn


class Tiny(nn.Module):
    def __init__(self, c=24, depth=7):
        super().__init__()
        self.down = nn.Conv2d(12, c, 3, padding=1)                      # works on 2 x 2 blocks: a quarter of the positions
        self.body = nn.Sequential(*[m for _ in range(depth) for m in (nn.ReLU(), nn.Conv2d(c, c, 3, padding=1))])
        self.up = nn.Conv2d(c, 12, 3, padding=1)

    def forward(self, x):
        y = nn.functional.pixel_unshuffle(x, 2)
        y = self.down(y); y = y + self.body(y)
        return x - nn.functional.pixel_shuffle(self.up(torch.relu(y)), 2)      # it predicts the noise


def load():
    import pathlib
    n = Tiny(); n.load_state_dict(torch.load(pathlib.Path(__file__).with_name("tiny.pt"), weights_only=True)); return n.eval()
