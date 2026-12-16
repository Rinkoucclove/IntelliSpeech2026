"""Batch inference for LA384 or a CSV of new layer-6 feature files."""
import argparse
import csv
from pathlib import Path

import torch

from c_cached_dataset import CachedLA384Dataset, collate_cached
from detector import BACKBONES, HEADS, ROOT, Detector


def read_feature(base, row, backbone):
    path = (base / row["feature_file"]).resolve()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        ident = obj.get("identity", {})
        expected = {"checkpoint": BACKBONES[backbone], "layer": 6, "sample_id": row["sample_id"]}
        for key, val in expected.items():
            if key in ident and ident[key] != val:
                raise ValueError(f"{path}: {key} mismatch")
        x = obj["features"]
    else:
        x = obj
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.size(1) != 768 or not x.size(0):
        raise ValueError(f"{path}: expected unpadded [L,768]")
    if x.dtype != torch.float32:
        raise TypeError(f"{path}: expected float32")
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path)
    source.add_argument("--csv", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--backbone", choices=BACKBONES, default="wav2vec2")
    p.add_argument("--head", choices=HEADS, default="mean_mlp")
    p.add_argument("--out", type=Path, default=Path("scores.csv"))
    p.add_argument("--segments", type=Path)
    a = p.parse_args()
    if a.segments and a.head != "segment_linear":
        p.error("--segments requires --head segment_linear")
    if a.csv:
        src = a.csv
        ds = None
    else:
        root = a.data or ROOT.parent / "B_to_C_LA384_L6_v1"
        src = root / "real_manifest.csv"
        ds = CachedLA384Dataset(a.backbone, a.split, root)
    paths = [src.resolve(), a.out.resolve()]
    if a.segments:
        paths.append(a.segments.resolve())
    if len(set(paths)) != len(paths):
        p.error("Use distinct input, output and segment paths")
    with src.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if ds is not None:
        meta = {r["sample_id"]:r for r in rows if r["split"] == a.split}
        rows = [meta[r["sample_id"]] for r in ds.rows]
    if not rows or any(not r.get("sample_id") for r in rows):
        p.error("Missing rows or sample_id")
    if any(k in rows[0] for k in ("score","probability","c_backbone","c_head")):
        p.error("Remove existing prediction columns before scoring")
    torch.set_num_threads(2)
    model = Detector(a.backbone, a.head)
    segments = []
    for start in range(0, len(rows), 16):
        subset = rows[start:start+16]
        if ds is None:
            samples = [dict(features=read_feature(src.parent, r, a.backbone),
                            sample_id=r["sample_id"], label=-1) for r in subset]
        else:
            samples = [ds[start+i] for i in range(len(subset))]
        b = collate_cached(samples)
        x, mask = b["features"], b["frame_mask"]
        out = model(x, mask)
        scores = out[:, 1] - out[:, 0]
        if a.segments:
            local, valid = model.segment_scores(x, mask)
            width = model.models[0].pool.width
        for i, r in enumerate(subset):
            if b["sample_ids"][i] != r["sample_id"]:
                raise ValueError("sample_id mismatch")
            if ds is not None and int(r["label"]) != b["label"][i].item():
                raise ValueError("label mismatch")
            if a.segments:
                for j in range(int(valid[i].sum())):
                    segments.append(dict(row_index=start+i, sample_id=r["sample_id"],
                        start_frame=j*width, end_frame=min((j+1)*width,int(mask[i].sum())),
                        segment_score=local[i,j].item()))
            r.update(c_backbone=a.backbone,c_head=a.head,score=scores[i].item(),
                     probability=out[i].softmax(0)[1].item())
    for path, records in [(a.out,rows), (a.segments,segments)]:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w",encoding="utf-8-sig",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            print(path, len(records))


if __name__ == "__main__":
    main()
