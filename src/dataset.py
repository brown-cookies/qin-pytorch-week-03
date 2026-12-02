import numpy as np
import torchvision
from torchvision import transforms


def load_caltech(path, size=224, download=True):

    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor()
    ])

    data = torchvision.datasets.Caltech101(
        root=path,
        download=download,
        transform=tf
    )

    return data
