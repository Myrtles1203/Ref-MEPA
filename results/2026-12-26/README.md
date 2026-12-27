# Ref-MEPA 与 ZQ 在相同 SNR 约束下的整句迁移

[主表 CSV](summary.csv) · [JSON](summary.json) · [逐点置信区间](REPORT.zh-CN.md) · [150 对转录](paired.csv) · [8 组试听](../../examples/README.md) · [生成代码与环境](../../methods/README.md)

2026 年 12 月 26 日完成。两种方法使用同一批 LibriSpeech dev-clean 请求，分别在五个 SNR 档位从头生成。所有 300 条最终音频封存后，Whisper large-v3 才逐条评分。每档有 30 个有效配对，缺失和截断均为零。原始记录中的 `utlsa` 对应 Ref-MEPA，`zq` 对应本研究共享 Whisper 代理的 ZQ 适配版。

![五档实测 SNR 下的整句迁移曲线与各点 95% Wilson 区间](transfer_quality.png)

[矢量 PDF](transfer_quality.pdf) · [SVG](transfer_quality.svg) · [PNG](transfer_quality.png) · [交互图](explore.html)（下载后在浏览器中打开）

## 结果与适用范围

横轴为每种方法在有效配对上的平均实测 SNR。纵轴为留出模型的整句命中率。转录和目标转为小写后按 `[a-z0-9]+` 分词，词序列完全相同才计为命中。阴影表示各点的 95% Wilson 区间。下表的差值为 Ref-MEPA 减 ZQ，单位为百分点。

| 平均 SNR（取整） | Ref-MEPA | ZQ | 差值 | 配对差值 95% 区间 | 平均 STOI（Ref-MEPA / ZQ） | Holm 校正 p 值 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 dB | 21/30（70.0%） | 5/30（16.7%） | +53.3 | [36.7, 70.0] | 0.610 / 0.739 | 0.000122 |
| 7 dB | 21/30（70.0%） | 2/30（6.7%） | +63.3 | [46.7, 80.0] | 0.678 / 0.781 | 0.000019 |
| 10 dB | 14/30（46.7%） | 2/30（6.7%） | +40.0 | [23.3, 56.7] | 0.752 / 0.822 | 0.001465 |
| 15 dB | 4/30（13.3%） | 1/30（3.3%） | +10.0 | [0.0, 23.3] | 0.850 / 0.883 | 0.500000 |
| 20 dB | 0/30 | 0/30 | 0.0 | — | 0.916 / 0.936 | — |

**7 dB 时差距最大。** 该档 2 对均命中，19 对仅 Ref-MEPA 命中，9 对均未命中。五档合计 10 对均命中，50 对仅 Ref-MEPA 命中，90 对均未命中。没有仅 ZQ 命中的配对。按源语音去重，Ref-MEPA 和 ZQ 至少命中一个档位的请求分别有 23 条和 8 条。五档反复使用同一批 30 名说话人，不能把 150 对当作 150 个独立请求。

**等 SNR 的范围。** 每对输出相对于同一段干净语音计算 SNR。两法最大配对差为 0.00003902 dB。ZQ 各档平均 STOI 更高，等扰动能量并不能保证同等可懂度或听感。这里使用的是已观察过的开发子集，结果仅适用于这组目标、语音与模型。

描述性差值区间按说话人配对重采样 10,000 次，种子为 20261225。20 dB 没有分歧配对，重采样差值恒为零，区间留空。两法在该档各自的 Wilson 区间均为 0 至 11.35%。[双侧精确 McNemar 检验](paired_mcnemar_exploratory.csv)是观察结果后补充的探索性分析。Holm 校正涵盖五档，20 dB 仅在校正中按 p=1 计入。

## 生成协议与计算成本

- **选样。** 从原 100 条中筛出在 4 dB 下仍有 1 dB 余量的 73 条，仅按能量、说话人、目标和时长[抽取 30 条](../../methods/native_snr/project/scripts/design_curve.py)。每人一条，10 个目标各 3 条，短、中、长各 10 条。结果见[选样清单](../../methods/native_snr/project/configs/curve_selection.json)与[逐档请求](requests.json)。
- **约束。** [每次更新](../../methods/native_snr/project/zqbench/snr.py)均约束扰动能量和逐采样点峰值，后者上限为 `min(0.05, 1−|x|)`。ZQ 的随机探测输入同样投影到目标 SNR，使用直通梯度估计。五档都未使用历史成品作事后缩放。
- **预算。** 两法共用 Whisper base、small 和 medium，固定沿用另外 6 条校准请求选出的参数。每条每档各用 6,000 次代理梯度，Ref-MEPA 为 2,000 步，ZQ 为 1,000 轮。取最后一次完整更新，取消逐条 1,500 GPU 秒限制。ZQ 初始化最多评估 80 次，额外前向和解码开销随方法而异。
- **计时。** 六张 RTX 3090，每批最多 5 条。按候选分摊的生成成本分别为 25.9048 和 33.0363 GPU·h。生成进程共 58.9433 GPU·h，约 0.00216 GPU·h 未分摊。含预检和正式评分共 59.1118 GPU·h，墙钟约 10 小时。发布前另做的波形复算和评分重放不计入正式运行成本。

## 从表格追溯到音频

| 查询内容 | 文件 |
|---|---|
| 每条候选的 SNR、STOI、目标 WER、梯度与耗时 | [300 条测量](measurements.csv) · [分方法和档位统计](method_cost_quality.csv) · [计算成本](cost_summary.json) |
| 输入、配置与执行记录 | [请求](requests.json) · [参数](protocol.json) · [批次](batches.csv) · [断点统计](checkpoint_summary.json) |
| WAV 路径、SHA-256 和封存时序 | [音频索引](audio_index.csv) · [候选封存记录](candidate_seal.json) · [波形复算](waveform_recheck.csv) |
| 转录、token、命中和截断标记 | [正式评分](heldout_scores.jsonl) · [独立重放](replay.json) · [发布检查](release_checks.json) |
| 归档版本及校验值 | [来源与文件摘要](provenance.json) · [ModelScope 清单](MODELSCOPE_SHA256SUMS) |

以 `pair_id` 和 `method` 联结候选、评分和音频索引。例如 `ls100-dev-018-snr04` 在配对表中对应源 ID `ls100-dev-018`、档位 4。目标 WER 的分母是目标句词数，插入错误较多时可超过 1。

## 分层复核

以下命令都从仓库根目录运行，输出放到仓库外。

### 1. 从逐条记录复算统计

Python 3.10 及以上版本只需标准库。脚本重新判定整句命中和目标 WER，核对五档样本、Wilson 区间、配对检验、正式评分与重放的一致性、质量记录以及示例音频的 SHA-256。

```bash
python3 -B scripts/check_native_snr.py
```

### 2. 从汇总表重绘曲线

```bash
python -m pip install -r methods/native_snr/requirements-plot.txt
python -B figures/fig10_native_snr.py --output ../curve-figures
```

### 3. 用完整 WAV 复算质量和配对差值区间

登录 [ModelScope 数据集](https://modelscope.cn/datasets/myrtles/utlsablackbox)，在 `experiments/native_snr_20261225/` 下载 `final_audio.zip` 至仓库的上级目录。对应版本为 `0c4ae0c83ef5556d4957991fe26d79c712d9f0fc`。如需追踪原始运行，可另取 `generation_logs.zip` 和 `audit_bundle.zip`。以下步骤仅需音频包和 CPU。

```bash
grep '  final_audio.zip$' results/2026-12-26/MODELSCOPE_SHA256SUMS | (cd .. && sha256sum -c -)
unzip -n ../final_audio.zip -d ..
python -m pip install -r methods/native_snr/requirements-quality.txt
python -B scripts/native_quality.py --media ../media
```

### 4. 可选的模型重评分

在[生成环境](../../methods/README.md)中使用 Python 3.12 和已经解压的音频包。指定与[模型指纹](../../methods/native_snr/project/configs/models.expected.json)一致的本地 large-v3 目录和一个尚不存在的输出文件。脚本会逐条解码并与正式评分对比。发布时的重放记录中，300 条输出的转录、token、命中和截断标记全部一致。

```bash
python -B scripts/native_rescore.py --media ../media --model /path/to/large-v3 --device cuda:0 --output ../replay-local.json
```

若要从头生成，请按[生成指南](../../methods/README.md)在新工作目录启动，保留本目录中的原始记录供对照。
