"""Cross-check direct inference vs training logs on all validation checkpoints."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from trainer import HERE, DEFAULT_DATA, Split, metadata, new_model
from c_cached_dataset import collate_cached
from metrics import metrics


@torch.no_grad()
def check(root, out):
    meta = metadata(root)
    with (out/'ablation_results.csv').open(encoding='utf-8-sig') as f:
        runs = list(csv.DictReader(f))
    assert len(runs) == len({r['run_id'] for r in runs})
    cfg = json.loads((out/'settings.json').read_text())
    assert len(runs) == len(cfg['experiments'])*len(cfg['models'])*len(cfg['seeds'])
    for backbone in cfg['models']:
        val = Split(root,backbone,'val',meta)
        batches = [collate_cached(val.samples[i:i+16]) for i in range(0,len(val.ids),16)]
        for row in runs:
            if row['model'] != backbone:
                continue
            saved = torch.load(out/'checkpoints'/(row['run_id']+'.pt'), map_location='cpu',weights_only=True)
            model = new_model(saved['config'])
            model.load_state_dict(saved['state'])
            model.eval()
            logits = torch.cat([model(b['features'], b['frame_mask']) for b in batches])
            m = metrics(val.labels.numpy(),(logits[:,1]-logits[:,0]).numpy())
            for key in m:
                assert abs(m[key]-float(row['val_'+key]))<1e-7, (row['run_id'],key,m)
            b = batches[0]
            x,mask = b['features'],b['frame_mask']
            altered = x.masked_fill(~mask.unsqueeze(-1), 1e4)
            torch.testing.assert_close(model(altered, mask),logits[:len(x)])
    for scores,expected in [([1,1],(.5,.5)),([0,1],(1,0)),([1,0],(0,1))]:
        np.testing.assert_allclose(list(metrics([0,1],scores).values()),expected)
    print('Validation replay and padding checks passed:',len(runs))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DEFAULT_DATA)
    p.add_argument('--results',type=Path,default=HERE/'results')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    check(args.data,args.results)
