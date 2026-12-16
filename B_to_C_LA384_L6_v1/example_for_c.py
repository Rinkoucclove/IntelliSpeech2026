"""Cached real data -> masked pooling -> untrained linear head; no encoder downloads."""
import argparse
import torch
from torch.utils.data import DataLoader
from c_cached_dataset import CachedLA384Dataset, collate_cached, masked_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("wavlm", "wav2vec2"), default="wavlm")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    ds = CachedLA384Dataset(model=args.model, split="train")
    batch = next(iter(DataLoader(ds, batch_size=8, collate_fn=collate_cached)))
    pooled = masked_mean(batch["features"], batch["frame_mask"])
    head = torch.nn.Linear(768, 2)
    logits = head(pooled)
    print("model:", args.model, "features:", list(batch["features"].shape))
    print("sample_ids:", batch["sample_ids"])
    print("labels:", batch["label"].tolist(), "scores shape:", list(logits.shape))
    print("Untrained head: interface example only, not detection results")


if __name__ == "__main__":
    main()
