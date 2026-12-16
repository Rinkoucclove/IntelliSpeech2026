# 成员 A：数据工程与评测交付包

**适用任务：语音伪造二分类（TTS / VC）。** 提供 ASVspoof 2019 LA、ASVspoof 2021 LA/DF、WaveFake 的统一索引、音频处理、Dataset/DataLoader、划分与指标。

**当前验收范围：软件、合成音频夹具，以及 ASVspoof 2021 LA/DF 官方 full keys 的全量解析；未下载或验收正式音频，未训练模型。** `data_manifest.csv` 和 `examples/synthetic/` 均为自动生成的短音调/噪声，`data_kind=synthetic`，不能用作训练数据、真实数据统计或论文性能。真实数据请见 `docs/真实数据准备.md`。

## 1. 快速验证

在解压后的本目录执行（Python >=3.10）：

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell 改用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements-torch.txt
python -m pytest -q
python demo.py --output-dir examples/synthetic
```

无需 GPU。`requirements-torch.txt` 包含测试依赖及 PyTorch；已有训练环境时通常只需要安装 `requirements.txt`。若不使用 PyTorch：

```bash
python -m pip install -r requirements.txt
python demo.py --numpy-only --output-dir examples/numpy_demo
```

NumPy 模式可独立运行索引、预处理、划分、审计、评测；完整测试套件需 pytest 与 PyTorch。

## 2. 真实数据索引

复制 `configs/data.example.json` 为 `configs/local.json`，修改 `roots`、协议路径和实际生成器目录。配置中的 `roots` 相对配置文件所在目录解析；`protocol`、`source_map`、`audio_dir` 相对相应 root 解析。目录名称是示例，解压后必须核对。

```bash
python manifest.py --config configs/local.json --output real_manifest.csv
python audit.py --manifest real_manifest.csv --config configs/local.json --output real_audit.json
```

建议先只在 `sources` 中保留一个数据源配置验证，再加其余数据源。审计会解码全部音频并计算内容哈希，正式数据运行可能较久。审计退出码 0 表示无硬错误，1 表示发现问题；**仍须人工阅读 warnings 和 source_disjoint_status**。`--metadata-only` 不检查文件与音频完整性。

## 3. 接给 B / C / E

```python
from torch.utils.data import DataLoader
from manifest import load_config
from dataset import AudioDataset, collate_audio

_, roots = load_config('configs/local.json')
ds = AudioDataset('real_manifest.csv', roots, split='train',
                  target_sr=16000, max_samples=64000, training=True, seed=42)
loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0,
                    collate_fn=collate_audio)
for epoch in range(3):
    ds.set_epoch(epoch)
    for batch in loader:
        wave = batch['waveform']        # float32 [B,T]
        labels = batch['label']         # int64 [B]
        lengths = batch['lengths']      # int64 [B]，不含 padding
        mask = batch['attention_mask']  # bool [B,T]，True 为真实采样点
        metadata = batch['metadata']    # list[dict]，含 sample_id / generator / codec
        # 由 B 接入 encoder；由 C 接池化与分类头。
```

默认 `max_samples=None` 保留全长，batch 右侧补零。64,000 采样点（16kHz 下 4 秒）只是可选配置，团队按模型需求确认；固定长度评测使用中心裁剪，训练使用可重复随机裁剪。短音频补零，返回有效长度。多声道取平均，重采样采用抗混叠 polyphase FIR；不做音量归一化、静音裁剪或增强。

训练随机裁剪由 seed + epoch + sample_id 决定，调用 `set_epoch` 后换裁剪。同一 epoch 的同一条音频固定裁剪。使用 `persistent_workers=False`（默认）让下一轮 worker 获得更新的 epoch；DataLoader 的 shuffle、训练模型随机种子由 C/E 另行配置。`mask` 是波形掩码；B 必须按编码器下采样后的长度另建 `[B,L]` 特征掩码，不能直接拿 `[B,T]` 去池化。

## 4. 接给 D：自定义未知生成器协议

先导出 WaveFake 未划分清单（可在单独配置中仅保留 WaveFake）：

```bash
python manifest.py --config configs/wavefake.local.json --output wavefake_manifest.csv
python split_protocol.py --manifest wavefake_manifest.csv --protocol configs/generator_split.example.json --output wavefake_split.csv
python audit.py --manifest wavefake_split.csv --config configs/wavefake.local.json --require-source-disjoint --require-generator-disjoint --output split_audit.json
```

`configs/wavefake.local.json` 需自行从示例配置复制、只保留 WaveFake source 和对应 root。生成器名称按实际配置填写。程序先对 source_id 稳定哈希排序，再按组分 train/val/test，之后仅保留各集合允许的生成器及其真人样本。与所属集合不符的生成版本会被排除，数量记录在 `.protocol.json`。源句独立、生成器独立，**不承诺说话人独立**（LJSpeech 为单说话人）。精确比例以源句组计，val/test 至少一组，余数归 train。每个集合缺一类就报错。

官方 2019 train/dev/eval 默认保留；2021 默认只用 full keys 的 eval，全部作为 test。**不要用 test 挑模型、阈值、分箱或校准参数；不要把 2021 progress 当成有标签验证集。** 这些是课程项目推荐协议，不是声称复现完整竞赛规则。

## 5. 统一评测

预测 CSV：

```csv
sample_id,score,probability
asvspoof2021:DF:DF_E_2000011,1.7,0.8455
```

`score` 可为任意有限实数，越大越假；`probability` 可选，必须是 **P(spoof)**，不能把 logits 当概率。二分类 `[B,2]` 输出若类别顺序为 0=真人/1=伪造，可记录 `score=logits[:,1]-logits[:,0]`，`probability=softmax(logits,dim=-1)[:,1]`。不要在测试集拟合校准器。

```bash
python metrics.py --manifest real_manifest.csv --predictions predictions_test.csv --split test --output metrics.json
```

预测必须覆盖本次 `--split` 的全部样本且不多不少；文件顺序可以任意。缺失、重复、多余 ID 一律拒绝。多协议或多数据集实验建议先导出精确的测试清单，分别评测，报告中注明清单及配置版本；不要把所有 test 混成一个主结果。

- `eer` 为 0–1，`eer_percent` 为百分数；AUC 为 0–1。
- EER 使用独立阈值 ROC 上 FPR/FNR 交点插值，并列分数整组处理。
- 此 EER 与官方离散取近似阈值实现可能不同，竞赛/论文可比表请用官方包；不要混用算法却省略说明。
- 同域生成器指标：该生成器 spoof + 同 dataset/track/split 的全部 bonafide 对照池，是真人池复用的条件评测，不可把各组人数相加当总人数。
- codec 指标：仅同 codec 样本；只含一类时 `status=single_class`、指标为 null。
- ECE 使用 10 个等宽 P(spoof) 分箱，箱内比较平均伪造概率与实际伪造频率；空箱忽略，p=1 归最后一箱。Brier 为概率平方误差均值。没有 probability 时不输出校准指标。
- 若读入“分数越高越真”的原始模型输出，显式加 `--score-direction bonafide`；probability 仍必须先转为 P(spoof)。

## 6. 文件清单与验收

| 文件 | 作用 |
|---|---|
| dataset.py / preprocessing.py | 统一波形输入与 batch |
| manifest.py / data_manifest.csv | 索引构建工具 / **合成示例索引** |
| split_protocol.py / configs/ | 自定义划分、路径及协议配置 |
| metrics.py | EER/AUC、ECE/Brier、按 ID 评测 |
| audit.py | 音频完整性、精确重复、元数据交叠审计 |
| demo.py / tests/ | 可重复的合成演示与回归测试 |
| 交接说明.md | 给下一位同学的最短接入说明 |
| docs/真实数据准备.md | 数据来源、目录与映射说明 |
| docs/评测协议.md | 分工边界、协议、指标及实验记录规范 |
| 验证报告.json / docs/验证记录.md | 已实际运行的验证与未验收事项 |
| docs/官方元数据核验.json | 官方 2021 LA/DF 标签包校验和、行数与解析记录 |

本模块不含 AASIST 复现、WavLM 权重、分类头或训练循环；分别由 E、B、C 实现。分工中的局部伪造样本生成与压缩扰动归 D，本模块保留其来源元数据并计算结果。
