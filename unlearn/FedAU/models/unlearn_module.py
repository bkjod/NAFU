import torch
import torch.nn as nn
from models.layers.conv2d import ConvBlock


class Unlearn_module(nn.Module):

    def __init__(self, num_classes,in_channels):
        super().__init__()
        self.num_classes=num_classes
        maxpoolidx = [1, 3, 7]
        layers = []
        inp = in_channels


        self.classifier_ul = nn.Linear(4*4*256, num_classes)

    def forward(self, x):


        x = x.view(x.size(0), -1)
        x = self.classifier_ul(x)


        return x

def unlearn_module(**kwargs):
    r"""AlexNet model architecture from the
    `"One weird trick..." <https://arxiv.org/abs/1404.5997>`_ paper.
    """
    model = Unlearn_module(**kwargs)
    return model
