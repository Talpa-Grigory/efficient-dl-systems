import torch
from torch import nn
from tqdm.auto import tqdm

from unet import Unet

from dataset import get_train_data

from scaler import StaticScaler, DynamicScaler


def train_epoch(
    train_loader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    criterion: torch.nn.modules.loss._Loss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_enabled: bool = True,
    scaler: str = None
) -> None:
    model.train()

    pbar = tqdm(enumerate(train_loader), total=len(train_loader))
    for i, (images, labels) in pbar:
        images = images.to(device)
        labels = labels.to(device)

        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
            outputs = model(images)
            loss = criterion(outputs, labels)
        # TODO: your code for loss scaling here

        optimizer.zero_grad()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        accuracy = ((outputs > 0.5) == labels).float().mean()

        pbar.set_description(f"Loss: {round(loss.item(), 4)} " f"Accuracy: {round(accuracy.item() * 100, 4)}")


def train(device_idx=0, amp_enabled=True, scaler_type=None, init_scale=2.):
    device = torch.device(f'cuda:{device_idx}')
    model = Unet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train_loader = get_train_data()

    if scaler_type is not None:
        if scaler_type == 'torch':
            scaler = torch.amp.GradScaler('cuda')
        elif scaler_type == 'static':
            scaler = StaticScaler(init_scale=init_scale)
        elif scaler_type == 'dynamic':
            scaler = DynamicScaler(init_scale=init_scale)
    else:
        scaler = None

    num_epochs = 5
    for epoch in range(0, num_epochs):
        train_epoch(train_loader, model, criterion, optimizer, device=device, amp_enabled=amp_enabled, scaler=scaler)
