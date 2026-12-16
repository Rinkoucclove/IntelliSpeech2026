# LA384 · 分类头接口

Python 3.10+，依赖见 requirements.txt。默认使用 facebook/wav2vec2-base 第 6 层、平均池化和 MLP，取种子 42、43、44 的平均 logits。无需重新训练。

## 已有结果

原始音频的预测在 results/evaluation/val_predictions.csv 和 test_predictions.csv。按 sample_id 关联。0 为真人，1 为伪造。score = logits[:, 1] - logits[:, 0]，越大越倾向伪造。probability 为伪造类 softmax 概率。

## 调用分类头

将 C_to_D_LA384 放在项目根目录，在同级脚本中调用。x 是 float32 的 [B,L,768] 张量，mask 是 bool 的 [B,L] 张量，True 表示有效帧，右侧补齐。模型和张量需放在同一设备。

```python
from C_to_D_LA384 import Detector

model = Detector().to(x.device)
logits = model(x, mask)                  # [B,2]
score = logits[:, 1] - logits[:, 0]      # [B]

global_head = Detector(head="mean_linear").to(x.device)
local_head = Detector(head="segment_linear").to(x.device)
global_score = global_head.score(x, mask)
local_score = local_head.score(x, mask)
window_scores, valid = local_head.segment_scores(x, mask)
```

局部编辑对照使用 mean_linear 和 segment_linear，保持特征和分类器类型一致。分段长度 50 帧，末段保留有效帧。整句分数先对每个种子取最大段分数，再跨种子平均。window_scores 为逐段跨种子平均值，无效段为 NaN。两种聚合顺序的结果可能不同。单个种子可传 seeds=(42,)。使用 WavLM 特征时传 backbone="wavlm"。

## 批量打分

进入 C_to_D_LA384 目录。复用原始缓存时，将 B_to_C_LA384_L6_v1 完整解压至同级目录，或用 --data 指定 B 目录。

```powershell
python -m pip install -r requirements.txt
python score.py --split test --out clean.csv
```

压缩、加噪或拼接后，需要用 B 的提取器重新计算特征。音频为 16 kHz 单声道，逐条提取第 6 层。每个 .pt 文件保存单条未补齐的 float32 [L,768] 张量，或包含 features 键的字典。新特征无需原始 B 缓存。输入 CSV 至少包含 sample_id 和 feature_file。文件路径相对 CSV 所在目录解析。其他列原样保留，可用 condition 区分同一语音的不同版本。

```csv
sample_id,feature_file,condition
utt001,features/utt001_clean.pt,clean
utt001,features/utt001_edit.pt,edit_20
```

```powershell
python score.py --csv inputs.csv --out scores.csv
python score.py --csv inputs.csv --head mean_linear --out global.csv
python score.py --csv inputs.csv --head segment_linear --out local.csv --segments windows.csv
```

windows.csv 中 row_index 是输入数据行的零起始编号，区间为 [start_frame, end_frame)。命令默认使用 wav2vec2，WavLM 特征需加 --backbone wavlm。

## 复现训练

使用原始 B 缓存。训练配置见 train_config.yaml，消融记录见 results/ablation_results.csv，权重在 results/checkpoints。

```powershell
python trainer.py --out rerun
python check.py --results rerun
python evaluate.py --results rerun
```
