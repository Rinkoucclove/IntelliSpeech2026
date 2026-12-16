# A → B ｜ ASVspoof 2019 LA 首轮正式数据

2026-12-14 · 版本 LA384-v1 · 供 WavLM 特征提取、缓存与首轮实验。音频已随包提供。请解压到独立目录，在本目录运行，不要混用旧包的 demo 清单或覆盖原项目。

## 1　读取正式音频

建议使用 Python 3.12。已装 PyTorch 的环境可以直接复用。

```sh
python -m pip install -r requirements.txt
python verify.py
```

校验会检查文件哈希、从协议重建清单、重新审计，并用 PyTorch DataLoader 读取三组全部样本。预期输出 train 192、val 96、test 96 以及 PASS。验证只检查完整性，不计算模型表现。

```python
from manifest import load_config
from dataset import AudioDataset, collate_audio
from torch.utils.data import DataLoader

_, roots = load_config("configs/local.json")
ds = AudioDataset("real_manifest.csv", roots, split="train", target_sr=16000,
                  max_samples=None, training=False)
loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_audio)
batch = next(iter(loader))
print(batch["waveform"].shape, batch["metadata"][0]["sample_id"])
```

## 2　清单与路径

正式入口为 real_manifest.csv。sample_id 全局标识形如 asvspoof2019:LA:LA_T_3653923。label 0 为真人，1 为伪造。score 越大越假。configs/local.json 中 roots.asv2019 为 ../LA，以配置文件所在目录为基准。load_config 会解析它。每行实际位置为 roots[row["root_key"]] / row["path"]。整包移动无需改路径。

- LA/ASVspoof2019_LA_{train,dev,eval}/flac/ 存放原始 FLAC。
- LA/{train,dev,eval}.cm.txt 是本批官方 CM 协议原行子集。
- LA/mapping.tsv 保留对应官方映射行，LA/source_map.csv 供清单构建使用。
- real_audit.json 是正式机器报告。审计范围和结论见下节。README.LA.txt 是原库说明，本包只包含上述子集。

## 3　审计与限制

本批 384 条共 1317.54 秒，全部可解码。缺失 0，损坏或无效 0，重复 sample_id、路径、精确 PCM 内容均为 0。train、val、test 两两对比，以上三类、协议说话人 ID、已映射来源键均无交集。train 与 val 共用 A01–A06，test 使用 A07–A19，保留官方攻击条件。

按官方 LA.zip 中各分区 FLAC 的目录记录顺序，保留列入对应 CM 协议的样本，按 train、dev、eval 先后取够下表数量。与先前分区来源键冲突的条目跳过，同分区顺延。首次筛查剔除了 dev 中 LA_D_5684697、LA_D_7464906、LA_D_9826064。没有跨区移动样本。每个入选文件读取时均核对 ZIP CRC，未下载完整 7.12 GiB 归档，未做整库 MD5 校验。

官方映射覆盖 384/384。真人 38 条用 VCTK_ID，语音转换 123 条用 VC_source_VCTK_ID，两者共用 vctk 命名空间。223 条 TTS 用输入文本 casefold 后提取连续单词字符，以空格连接，取 UTF-8 SHA-256。已核实的范围限于这些键。不同录音 ID 的同一句话、真人或 VC 与 TTS 之间的同文、近似重录、裁剪或重编码变体及跨库泄漏未完全核实。不能据此宣称完全无泄漏。

复现命令如下，使用新文件名以保留原始结果。

```sh
python manifest.py --config configs/local.json --output rebuilt.csv
python audit.py --manifest rebuilt.csv --config configs/local.json --require-source-disjoint --output checked.json
```

## 4　首轮固定划分

| 官方分区 | split | 真人 | 伪造 | 用途 |
|---|---|---:|---:|---|
| train | train | 13 | 179 | 训练分类器 |
| dev | val | 7 | 89 | 选模型、选层、调阈值与校准 |
| eval | test | 18 | 78 | 所有选择冻结后仅做最终评估 |

不重新随机划分。测试集不得用于选择模型、层、阈值或其他超参数。验证集真人仅 7 条，首轮结果仅供流程验证和初步实验，不代表全库成绩。

## 5　预处理与缓存

16 kHz、单声道、全长，max_samples=None。不开随机或固定裁剪，不做增强和静音截断。批内右侧补零，lengths 表示有效采样点数。attention_mask 为波形掩码，按编码器实际下采样换算特征有效长度后再缓存，避免保存补齐帧。固定模型使用 eval 模式。缓存按 LA384-v1、sample_id、模型及版本、层、预处理和长度策略区分。若以后需要裁剪，先约定长度、位置、种子和缓存版本，不能混用现有缓存。

## 来源和后续范围

- [爱丁堡大学 ASVspoof 2019 数据库](https://doi.org/10.7488/ds/2555) 选 LA.zip。署名、许可和原说明见 CITATION.txt、LICENSE.txt、README.LA.txt。
- [官方源映射](https://www.asvspoof.org/asvspoof2019/ASVspoof2019_2021_VCTK_VCC_MetaInfo.tar.gz) 使用 ASVspoof2019_LA_VCTK_MetaInfo.tsv。见 README.mapping.txt 与 LICENSE.mapping.txt。
- 本次不含 2019 LA 其余样本、[2021 LA/DF](https://www.asvspoof.org/index2021.html) 音频、[WaveFake](https://zenodo.org/records/5642694) 和配套 LJSpeech 真人语料。日语扩展另需 JSUT。2021 之前只核过 full keys。上述数据均不进入本轮。
