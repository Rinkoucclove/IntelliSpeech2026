# 成员 D · 语音伪造检测泛化与鲁棒性

本目录评估成员 C 已训练的分类头。主实验固定 `facebook/wav2vec2-base` 的第 6 层、平均池化 MLP 和种子 42/43/44 的平均 logits。局部替换对比平均池化线性头和每 50 帧分段的线性头。统一采用成员 A 的插值 EER 和 ROC AUC，分数越高越倾向伪造。

[汇总 CSV](generalization_results.csv) 记录样本数、两项指标、相对干净音频的差值和逐条预测路径。[实验分析](实验分析.md) 包含结果解释和各子实验的样本范围。

| 文件 | 用途 |
| --- | --- |
| `cross_generator_test.py` | 检查训练、验证和测试的生成器与源 ID，复算整体和逐攻击指标 |
| `augmentation.py` | 编解码往返、重采样、加噪和电话带宽模拟 |
| `robustness_test.py` | 对 LA384 的同一批测试音频配对打分，保存解码与实际输入长度 |
| `local_edit_test.py` | 同一真人宿主上的真、伪两种替换，保存逐条和逐窗口分数 |
| `cross_dataset_test.py` | 根据官方标签与源映射建立跨域子集，重新提取特征并打分 |
| `inference.py`、`common.py` | 固定检查点推理、B/C 一致性核验、CSV 输出与汇总 |

## 在本机复现

从仓库根目录执行。结果使用 Python 3.10、PyTorch 2.9.1 CPU、Transformers 4.57.3、SoundFile 0.13.1、NumPy 2.1.2 和 FFmpeg 8.0 生成。FFmpeg 需提供 libmp3lame、AAC、libopus 和 FLAC 解码。仓库根目录已有 A、B、C 模块。

```bash
python -m pip install torch==2.9.1 transformers==4.57.3 soundfile==0.13.1 numpy==2.1.2 requests
python D_generalization/cross_generator_test.py
python D_generalization/common.py
```

跨生成器复算使用仓库中的 C 组预测，无需下载模型。要重新打分，先将 `config.json`、`preprocessor_config.json` 和 `pytorch_model.bin` 放进 `D_generalization/models/wav2vec2-base/`。使用 B 缓存记录的 [Hugging Face 修订版本](https://huggingface.co/facebook/wav2vec2-base/tree/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8)。模型和外部音频缓存由本地 `.gitignore` 排除。外部数据的准备方式见下段。

```bash
python D_generalization/inference.py
python D_generalization/robustness_test.py
python D_generalization/local_edit_test.py
python D_generalization/cross_dataset_test.py --track LA
python D_generalization/cross_dataset_test.py --track DF
python D_generalization/common.py
```

跨域脚本读取 `D_generalization/external/` 中的 [LA 和 DF 官方评测标签](https://www.asvspoof.org/index2021.html)、[源语料映射](https://www.asvspoof.org/asvspoof2019/ASVspoof2019_2021_VCTK_VCC_MetaInfo.tar.gz)，以及 [LA 官方音频](https://zenodo.org/records/4837263) 和 [DF 官方音频第一分卷](https://zenodo.org/records/4835108) 的连续档案前缀。文件名分别为 `LA-keys-full.tar.gz`、`DF-keys-full.tar.gz`、`source_mapping.tar.gz`。可执行 `python D_generalization/fetch_archive_prefix.py LA 6` 和 `python D_generalization/fetch_archive_prefix.py DF 12` 补齐前缀。使用完整本地档案时可传 `--archive`，并用 `--max-files` 调整读取的前缀样本数。精确下载字节数、SHA256、排除项和分层样本数见 `results/cross_dataset_*_audit.json`。

## 横向比较

各模型对同一版本的测试清单输出 `sample_id,score`，确保覆盖的 ID 和标签一致。每个模型需注明检查点、训练与验证来源和预处理。统一约定 0 为真人、1 为伪造，分数越高越倾向伪造。组内 EER 和 ROC AUC 由 [A 的评测模块](../A_data_evaluation/metrics.py) 计算。官方离散 EER 和 min t-DCF 按各自赛道的官方协议报告。2021 LA 80 条与 DF 52 条均为子集，逐条预测中的 ID 可用于固定同一比较清单。
