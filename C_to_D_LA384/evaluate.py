"""Score only the configuration locked in selection.json, with direct frame inputs."""
import argparse
import json
from pathlib import Path
import torch
from c_cached_dataset import collate_cached
from metrics import metrics
from trainer import HERE, DEFAULT_DATA, Split, metadata, new_model, write_csv, write_json


def load_selected(folder):
    selection = json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    models = {}
    for name in selection['run_ids']:
        payload = torch.load(folder/'selected'/(name+'.pt'),map_location='cpu',weights_only=True)
        c = payload['config']
        if name != c['run_id'] or any(c[k]!=selection['winner'][k] for k in ('model','experiment')):
            raise ValueError('Checkpoint mismatch')
        model = new_model(c)
        model.load_state_dict(payload['state'])
        models[name] = model.eval()
    return selection, models


@torch.no_grad()
def predict(models, features, frame_mask):
    """For D/E. Input [B,L,768] plus True-valid mask. Output mean logits [B,2]."""
    return torch.stack([model(features,frame_mask) for model in models.values()]).mean(0)


@torch.no_grad()
def evaluate(root,folder,out):
    selection, models = load_selected(folder)
    meta = metadata(root)
    out.mkdir(exist_ok=True,parents=True)
    report = {}
    for split in ['val','test']:
        data = Split(root,selection['winner']['model'],split,meta)
        rows = []
        for offset in range(0,len(data.ids),16):
            batch = collate_cached(data.samples[offset:offset+16])
            logits = torch.stack([model(batch['features'],batch['frame_mask']) for model in models.values()])
            scores = logits[:,:,1]-logits[:,:,0]
            avg = logits.mean(0)
            for j,sid in enumerate(batch['sample_ids']):
                row = dict(meta[sid])
                row.update(score=(avg[j,1]-avg[j,0]).item(),probability=avg[j].softmax(0)[1].item())
                row.update({name:scores[k,j].item() for k,name in enumerate(models)})
                rows.append(row)
        write_csv(out/(split+'_predictions.csv'),rows)
        report[split] = {key:metrics([int(r['label']) for r in rows],[r[key] for r in rows])
                         for key in [*models,'score']}
    write_json(out/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DEFAULT_DATA)
    p.add_argument('--results',type=Path,default=HERE/'results')
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    evaluate(args.data,args.results,args.out or args.results/'evaluation')
