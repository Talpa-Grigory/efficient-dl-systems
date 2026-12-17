import typing as tp

import torch
import torch.nn as nn
import torch.optim as optim
import dataset
import pandas as pd

from torch.utils.data import DataLoader
from tqdm import tqdm

from clothes_cache import load_cached_datasets
from utils import Settings, Clothes, seed_everything
from vit import ViT


def get_vit_model() -> torch.nn.Module:
    model = ViT(
        depth=12,
        heads=4,
        image_size=224,
        patch_size=32,
        num_classes=20,
        channels=3,
    ).to(Settings.device)
    return model


def get_loaders() -> torch.utils.data.DataLoader:
    # dataset.download_extract_dataset()
    # train_transforms = dataset.get_train_transforms()
    # val_transforms = dataset.get_val_transforms()

    # frame = pd.read_csv(f"{Clothes.directory}/{Clothes.csv_name}")
    # train_frame = frame.sample(frac=Settings.train_frac)
    # val_frame = frame.drop(train_frame.index)

    # train_data = dataset.ClothesDataset(
    #     f"{Clothes.directory}/{Clothes.train_val_img_dir}", train_frame, transform=train_transforms
    # )
    # val_data = dataset.ClothesDataset(
    #     f"{Clothes.directory}/{Clothes.train_val_img_dir}", val_frame, transform=val_transforms
    # )

    train_data, val_data = load_cached_datasets()

    print(f"Train Data: {len(train_data)}")
    print(f"Val Data: {len(val_data)}")

    train_loader = DataLoader(dataset=train_data, batch_size=Settings.batch_size, shuffle=True, num_workers=16, pin_memory=True)
    val_loader = DataLoader(dataset=val_data, batch_size=Settings.batch_size, shuffle=False, num_workers=16, pin_memory=True)

    return train_loader, val_loader


def run_epoch(model, train_loader, val_loader, criterion, optimizer, prof=None, max_steps=None, amp_enabled=False) -> tp.Tuple[float, float]:
    epoch_loss, epoch_accuracy = 0, 0
    val_loss, val_accuracy = 0, 0
    model.train()

    for i, (data, label) in enumerate(tqdm(train_loader, desc="Train")):
        data = data.to(Settings.device, non_blocking=True)
        label = label.to(Settings.device, non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp_enabled):
            output = model(data)
            loss = criterion(output, label)
        acc = (output.argmax(dim=1) == label).float().mean()
        epoch_accuracy += acc.detach() / len(train_loader)
        epoch_loss += loss.detach() / len(train_loader)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if prof is not None:
            prof.step()
        if max_steps is not None and i >= max_steps - 1:
            break
        

    model.eval()
    with torch.no_grad():
        for i, (data, label) in enumerate(tqdm(val_loader, desc="Val")):
            data = data.to(Settings.device, non_blocking=True)
            label = label.to(Settings.device, non_blocking=True)
            output = model(data)
            loss = criterion(output, label)
            acc = (output.argmax(dim=1) == label).float().mean()
            val_accuracy += acc.detach() / len(train_loader)
            val_loss += loss.detach() / len(train_loader)
            if max_steps is not None and i >= max_steps - 1:
                break

    return float(epoch_loss), float(epoch_accuracy), float(val_loss), float(val_accuracy)


def main(prof=None, max_steps=None, amp_enabled=False):
    seed_everything()
    model = get_vit_model()
    train_loader, val_loader = get_loaders()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Settings.lr)

    run_epoch(model, train_loader, val_loader, criterion, optimizer, prof, max_steps, amp_enabled)


if __name__ == "__main__":
    main()
