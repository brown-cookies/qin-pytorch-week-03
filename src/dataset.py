import numpy as np
import torchvision
from torchvision import transforms


def _to_rgb(img):
    return img.convert("RGB")


def load_caltech(path, size=224, download=True):

    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.Lambda(_to_rgb),
        transforms.ToTensor()
    ])

    data = torchvision.datasets.Caltech101(
        root=path,
        download=download,
        transform=tf
    )

    return data
