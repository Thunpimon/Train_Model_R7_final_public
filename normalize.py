import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm


def compute_mean_std(data_dir, image_size=640):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=2)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    n_samples = 0
    for images, _ in tqdm(loader, desc="คำนวณ mean/std"):
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        n_samples += batch_samples
    mean /= n_samples
    std /= n_samples
    return mean.tolist(), std.tolist()


if __name__ == '__main__':
    mean, std = compute_mean_std('final_dataset', image_size=640)
    print(f"mean = {mean}")
    print(f"std  = {std}")