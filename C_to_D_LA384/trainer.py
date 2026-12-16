"""Train on B's immutable LA384 cache. Select on validation only."""
import argparse
import csv
import json
import platform
import shutil
import statistics
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from c_cached_dataset import CachedLA384Dataset, collate_cached
from classifier import SpeechClassifier
from losses import make_loss
from metrics import metrics

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / 'B_to_C_LA384_L6_v1'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def metadata(root):
    with (root/'real_manifest.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    meta = {r['sample_id']:r for r in rows}
    if len(meta) != 384 or len(meta) != len(rows):
        raise ValueError('Expected 384 unique sample IDs')
    return meta


class Split:
    def __init__(self, root, backbone, split, meta):
        ds = CachedLA384Dataset(backbone, split, root)
        self.samples = list(ds)
        self.labels = torch.tensor([s['label'] for s in self.samples])
        self.ids = [s['sample_id'] for s in self.samples]
        self.identity = ds.rows[0]['identity']
        self.cache = {}
        if set(self.ids) != {i for i,r in meta.items() if r['split']==split}:
            raise ValueError('Manifest split mismatch')
        for i,y in zip(self.ids, self.labels.tolist()):
            if int(meta[i]['label']) != y:
                raise ValueError(i)

    def forward(self, model, pooling, indices):
        if pooling == 'attention':
            batch = collate_cached([self.samples[i] for i in indices.tolist()])
            return model(batch['features'], batch['frame_mask'])
        # Frozen pooling is independent of the head. Cache separately per split.
        if pooling not in self.cache:
            with torch.no_grad():
                batch = collate_cached(self.samples)
                self.cache[pooling] = model.pool(batch['features'], batch['frame_mask'])
        z = self.cache[pooling]
        return model.classify(tuple(t[indices] for t in z) if isinstance(z,tuple) else z[indices])


def new_model(c):
    return SpeechClassifier(768,c['pooling'],c['classifier'],c['hidden'])


def sampling(y, kind, gen):
    if kind == 'balanced':
        weights = 1.0/torch.bincount(y)[y]
        return torch.multinomial(weights,len(y),replacement=True,generator=gen)
    if kind != 'shuffle':
        raise ValueError(kind)
    return torch.randperm(len(y),generator=gen)


@torch.no_grad()
def validate(model, val, c):
    model.eval()
    out = torch.cat([val.forward(model,c['pooling'],idx)
                     for idx in torch.arange(len(val.ids)).split(16)])
    return metrics(val.labels.numpy(),(out[:,1]-out[:,0]).numpy())


def fit(train, val, c, output, history):
    torch.manual_seed(c['seed'])
    gen = torch.Generator().manual_seed(c['seed'])
    model = new_model(c)
    opt = {'Adam':torch.optim.Adam, 'AdamW':torch.optim.AdamW}[c['optimizer']](
        model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    loss_fn = make_loss(c['loss'],train.labels)
    best = None
    for epoch in range(1,c['epochs']+1):
        model.train()
        total = 0.
        for idx in sampling(train.labels,c['sampling'],gen).split(c['batch_size']):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(train.forward(model,c['pooling'],idx),train.labels[idx])
            if not torch.isfinite(loss):
                raise ArithmeticError(c['run_id'])
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        m = validate(model,val,c)
        history.append(dict(run_id=c['run_id'],epoch=epoch,train_loss=total/len(train.ids),
                            val_auc=m['auc'],val_eer=m['eer']))
        key = (m['auc'],-m['eer'])
        if best is None or key > best:
            best, best_epoch, state = key, epoch, deepcopy(model.state_dict())
        elif epoch-best_epoch >= c['patience']:
            break
    torch.save(dict(config=c,state=state,best_epoch=best_epoch),output/'checkpoints'/(c['run_id']+'.pt'))
    return dict(**c,params=sum(p.numel() for p in model.parameters()),best_epoch=best_epoch,
                epochs_run=epoch,val_auc=best[0],val_eer=-best[1])


def train_all(root,out,cfg):
    meta = metadata(root)
    (out/'checkpoints').mkdir(parents=True,exist_ok=True)
    runs, history, summary = [], [], []
    write_json(out/'settings.json',cfg)
    write_json(out/'environment.json',dict(python=platform.python_version(),torch=str(torch.__version__),
              numpy=np.__version__,system=platform.system(),device='cpu',threads=torch.get_num_threads()))
    for backbone in cfg['models']:
        train = Split(root,backbone,'train',meta)
        val = Split(root,backbone,'val',meta)
        ident = train.identity
        for name, overrides in cfg['experiments'].items():
            config = dict(owner='C',model=backbone,experiment=name,layer=6,checkpoint=ident['checkpoint'],
                          revision=ident['checkpoint_revision'],dataset='ASVspoof2019-LA384-v1',
                          split='train192/val96',generator='A01-A06 + bonafide',
                          codec='unknown',compression='none added',hidden=cfg['hidden'],
                          epochs=cfg['epochs'],patience=cfg['patience'],**(cfg['base']|overrides))
            group = []
            for seed in cfg['seeds']:
                c = dict(config,seed=seed,run_id=f'{backbone}_{name}_{seed}')
                group.append(fit(train,val,c,out,history))
            runs.extend(group)
            row = dict(model=backbone,experiment=name,params=group[0]['params'])
            for metric in ['val_auc','val_eer']:
                values = [r[metric] for r in group]
                row[metric+'_mean'] = statistics.mean(values)
                row[metric+'_sd'] = statistics.stdev(values) if len(values)>1 else 0.
            print(row,flush=True)
            summary.append(row)
        del train,val
    summary.sort(key=lambda r:(-r['val_auc_mean'],r['val_eer_mean'],r['params']))
    winner = summary[0]
    selected = [r['run_id'] for r in runs if (r['model'],r['experiment'])==
                (winner['model'],winner['experiment'])]
    write_csv(out/'ablation_results.csv',runs)
    write_csv(out/'history.csv',history)
    write_csv(out/'summary.csv',summary)
    write_json(out/'selection.json',dict(winner=winner,run_ids=selected,
        rule='Max mean validation AUC, then min mean validation EER, then fewer parameters, then config order.'))
    for name in selected:
        (out/'selected').mkdir(exist_ok=True)
        shutil.copyfile(out/'checkpoints'/(name+'.pt'),out/'selected'/(name+'.pt'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DEFAULT_DATA)
    p.add_argument('--out',type=Path,default=HERE/'rerun')
    p.add_argument('--config',type=Path,default=HERE/'train_config.yaml')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train_all(args.data,args.out,json.loads(args.config.read_text(encoding='utf-8')))
