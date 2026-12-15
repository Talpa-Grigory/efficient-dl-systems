import time
from enum import Enum
from statistics import mean, median

import torch
from torch.utils.data import DataLoader

from transformer import TransformerModel, generate_square_subsequent_mask
from dataset import BrainDataset, BigBrainDataset, UltraBigBrainDataset, UltraDuperBigBrainDataset, UltraBigBrainBatchSampler, collate_fn

DATA_PATH = 'data/wikitext-103-raw-v1'

BATCH_SIZE = 32
VOCAB_SIZE = 30522

class DataMode(Enum):
    BRAIN = 1
    BIG_BRAIN = 2
    ULTRA_BIG_BRAIN = 3
    ULTRA_DUPER_BIG_BRAIN = 4


def get_gpt2_model(ntoken=VOCAB_SIZE, d_model=1024, nhead=8, nlayers=1) -> torch.nn.Module:
    return TransformerModel(
        ntoken=ntoken,
        d_model=d_model,
        nhead = nhead,
        d_hid = 4*d_model,
        nlayers = nlayers
    )


def run_epoch(data_mode: DataMode) -> dict[str, str | int | float]:
    if data_mode == DataMode.BRAIN:
        dataset = BrainDataset(DATA_PATH)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE)
    elif data_mode == DataMode.BIG_BRAIN:
        dataset = BigBrainDataset(DATA_PATH)
        dataloader = DataLoader(dataset, collate_fn=collate_fn, batch_size=BATCH_SIZE)
    else:
        raise NotImplementedError(data_mode)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = get_gpt2_model().to(device)
    timings = []

    for batch_idx, (inputs, _) in enumerate(dataloader):
        inputs = inputs.to(device)
        inputs = inputs.transpose(0, 1)
        seq_len = inputs.shape[0]
        mask = generate_square_subsequent_mask(seq_len).to(device)

        # Warm up on the first batch, then measure it like every other batch.
        if batch_idx == 0:
            for _ in range(10):
                model(inputs, mask)

        torch.cuda.synchronize(device)
        start = time.perf_counter()

        output = model(inputs, mask)

        torch.cuda.synchronize(device)
        end = time.perf_counter()
        del output
        timings.append((end - start) * 1000)

    stats = {
        "mode": data_mode.name,
        "device": str(device),
        "batches": len(timings),
        "min_ms": min(timings),
        "mean_ms": mean(timings),
        "median_ms": median(timings),
        "max_ms": max(timings),
    }
    print(
        f"{data_mode.name} | {device} | {len(timings)} batches | forward (ms/batch)\n"
        f"{'Min':>12}{'Mean':>12}{'Median':>12}{'Max':>12}\n"
        f"{stats['min_ms']:12.3f}{stats['mean_ms']:12.3f}"
        f"{stats['median_ms']:12.3f}{stats['max_ms']:12.3f}"
    )
    return stats
