from pathlib import Path
from typing import Optional

import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data import Sampler, IterableDataset
from transformers import AutoTokenizer


MAX_LENGTH = 640
PAD_TOKEN_IDX=0

class BrainDataset(Dataset):
    def __init__(self, data_path: str, max_length: int = MAX_LENGTH, pad_token_idx=PAD_TOKEN_IDX):

        def _load_lines(data_path: str) -> list[str]:
            files = sorted(Path(data_path).glob("train-*.txt"))

            lines = []
            for path in files:
                with path.open(encoding="utf-8") as file:
                    for line in file:
                        line = line.strip()
                        if line:
                            lines.append(line)
            return lines

        def add_padding(tokens):
            return tokens + [pad_token_idx] * (max_length - len(tokens))

        lines = _load_lines(data_path)

        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.data = []

        for line in lines:
            tokens = self.tokenizer.convert_tokens_to_ids(self.tokenizer.tokenize(line))
            if len(tokens) < 2 or len(tokens) > max_length:
                continue          
            elif len(tokens) < max_length:
                tokens = add_padding(tokens)
            self.data.append(torch.tensor(tokens))

    def __getitem__(self, idx: int):
        return self.data[idx][:-1], self.data[idx][1:]

    def __len__(self):
        return len(self.data)


class BigBrainDataset(Dataset):
    def __init__(self, data_path: str, max_length: int = MAX_LENGTH):
        def _load_lines(data_path: str) -> list[str]:
            files = sorted(Path(data_path).glob("train-*.txt"))

            lines = []
            for path in files:
                with path.open(encoding="utf-8") as file:
                    for line in file:
                        line = line.strip()
                        if line:
                            lines.append(line)
            return lines

        lines = _load_lines(data_path)

        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.data = []

        for line in lines:
            tokens = self.tokenizer.convert_tokens_to_ids(self.tokenizer.tokenize(line))
            if len(tokens) < 2 or len(tokens) > max_length:
                continue          
            self.data.append(torch.tensor(tokens))

    def __getitem__(self, idx: int):
        return self.data[idx][:-1], self.data[idx][1:]

    def __len__(self):
        return len(self.data)


class UltraBigBrainDataset(Dataset):
    def __init__(self, data_path: str, max_length: int = MAX_LENGTH, n_bins: int = 1):
        pass

    def __getitem__(self, idx: int):
        pass


class UltraDuperBigBrainDataset(Dataset):
    def __init__(self, data_path: str, max_length: int = MAX_LENGTH):
        pass

    def __getitem__(self, idx: int):
        pass


def collate_fn(
    batch: list[tuple[str, torch.Tensor]], max_length: Optional[int] = MAX_LENGTH
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pad each sequence of the incoming sequences list
    :param batch: a list of the objects received from the dataset by __getitem__
    :param max_length: maximum sequence length to pad to (for "Brain" approach only)
    :return: tuple of padded sequences and corresponding training targets
    """
    inputs, labels = zip(*batch)
    max_length = max(map(len, inputs))

    padded_inputs, padded_labels = [], []

    for input, labels in batch:
        padding = torch.zeros(max_length - len(input), dtype=input.dtype)

        padded_inputs.append(torch.cat([input, padding]))
        padded_labels.append(torch.cat([labels, padding]))

    return torch.stack(padded_inputs), torch.stack(padded_labels)



class UltraBigBrainBatchSampler(Sampler):

    def __init__(self, batch_size: int, max_length: Optional[int] = MAX_LENGTH):
        pass

    def __len__(self):
        pass

    def __iter__(self):
        pass
