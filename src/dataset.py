import torch
import torchvision
import torchvision.transforms.v2 as v2

RESNET50_RESIZE_SIZE = 232
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _to_rgb(img):
    return img.convert("RGB")


def train_tf(size, image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD):
    return v2.Compose([
        v2.Lambda(_to_rgb),
        v2.ToImage(),
        v2.RandomResizedCrop(size, antialias=True),
        v2.RandomHorizontalFlip(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=image_mean, std=image_std),
    ])


def eval_tf(size, image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD):
    return v2.Compose([
        v2.Lambda(_to_rgb),
        v2.Resize(RESNET50_RESIZE_SIZE, antialias=True),
        v2.CenterCrop(size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=image_mean, std=image_std),
    ])


def load_caltech(path, size=224, download=True, train=False):
    if train:
        tf = train_tf(size)
    else:
        tf = eval_tf(size)

    data = torchvision.datasets.Caltech101(
        root=path,
        download=download,
        transform=tf
    )

    return data
