"""Build the local uint8 cache or open it with load_cached_datasets()."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from tqdm import tqdm

from utils import Clothes, Settings

DATA = Path(__file__).resolve().parent / Clothes.directory
CACHE = DATA / "clothes_224_uint8.pt"
PREPROCESS = T.Compose([T.Resize((320, 320)), T.CenterCrop(224), T.PILToTensor()])


def read_image(name):
    with Image.open(DATA / Clothes.train_val_img_dir / f"{name}.jpg") as image:
        return PREPROCESS(image.convert("RGB"))


def build_cache():
    frame = pd.read_csv(DATA / Clothes.csv_name)
    classes = frame["label"].unique().tolist()
    label_ids = {name: i for i, name in enumerate(classes)}
    # Match seed_everything() and the original get_loaders() split.
    train = frame.sample(frac=Settings.train_frac, random_state=595959)
    val = frame.drop(train.index)
    cache = {"classes": classes}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for split, rows in (("train", train), ("val", val)):
            names = rows["image"].tolist()
            images = torch.empty((len(names), 3, 224, 224), dtype=torch.uint8)
            for i, img in enumerate(tqdm(pool.map(read_image, names), total=len(names), desc=split)):
                images[i].copy_(img)
            cache[split] = {
                "images": images,
                "labels": torch.tensor(rows["label"].map(label_ids).to_numpy(), dtype=torch.long),
                "names": names,
            }

    with NamedTemporaryFile(dir=DATA, delete=False) as tmp:
        torch.save(cache, tmp)
    Path(tmp.name).replace(CACHE)
    print(CACHE)


class CachedClothesDataset(Dataset):
    def __init__(self, split, transform):
        self.images = split["images"]
        self.labels = split["labels"]
        self.img_list = split["names"]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.images[index]), self.labels[index]


def load_cached_datasets():
    cache = torch.load(CACHE, map_location="cpu", weights_only=True, mmap=True)
    train_transform = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.AugMix(),
        T.ConvertImageDtype(torch.float32),
    ])
    return (
        CachedClothesDataset(cache["train"], train_transform),
        CachedClothesDataset(cache["val"], T.ConvertImageDtype(torch.float32)),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    build_cache()
