import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

'''
#### LOADING DATA ####
def load_data(data_dir, batch_size=32, augment=False, image_size=(128, 128)):
    """
    Loads dataset with configurable image size and optional augmentation.
    """

    if augment:
        transform = transforms.Compose([
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    else:
        transform = transforms.Compose([
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Resize(image_size),  # dynamic resize here
            transforms.ToTensor(),
        ])

    dataset = datasets.ImageFolder(root=f"{data_dir}", transform=transform)

    train_size = int(0.7 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size, shuffle=True)

    return train_loader, val_loader, dataset.classes

def visualize_data(train_loader, classes, num_samples=6):
    #get a batch of images
    dataiter = iter(train_loader)
    images, labels = next(dataiter)

    images = images.numpy().transpose(0, 2, 3, 1) #convert cgw to hnc for matplotlib
    #images = (images * 0.5)*0.5 #De - normalise (if normalization was applied)

    #Display the batch
    fig , axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for i in range(num_samples):
        axes[i].imshow(np.clip(images[i], 0, 1))
        axes[i].axis('off')
        axes[i].set_title(f"{classes[labels[i].item()]}")

    plt.show()
'''

def load_data(data_dir, batch_size=32, augment=False):
    """
    Loads dataset with configurable augmentation and 224x224 resizing.
    Splits dataset into 70% training and 30% validation.
    """

    if augment:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    dataset = datasets.ImageFolder(root=data_dir, transform=transform)

    train_size = int(0.7 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, dataset.classes


def visualize_data(train_loader, classes, num_samples=5):

    data_iter = iter(train_loader)
    images, labels = next(data_iter)

    images = images[:num_samples].numpy().transpose(0, 2, 3, 1)  # CHW → HWC

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for i in range(num_samples):
        axes[i].imshow(np.clip(images[i], 0, 1))
        axes[i].axis('off')
        axes[i].set_title(f"Label: {classes[labels[i].item()]}")
    plt.show()

