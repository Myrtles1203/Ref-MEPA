# 方法、环境与复现入口

从仓库根目录运行命令。若只想核对论文表格，请直接使用[统计复核指南](../results/2026-12-26/README.md)，无需创建生成环境。

## 从结果找到实现

| 实验 | 方法与代码 | 入口及参数 |
|---|---|---|
| LibriSpeech30，生成阶段约束 SNR | [Ref-MEPA 与 ZQ](native_snr/project/zqbench/algorithms.py) · [SNR 约束](native_snr/project/zqbench/snr.py) · [模型读出](native_snr/project/zqbench/models.py) | [实验配置](native_snr/project/configs/curve.json) · [选样](native_snr/project/scripts/design_curve.py) · [调度](native_snr/project/scripts/run_curve.py) · [原分析](native_snr/analyse_curve.py) |
| LibriSpeech100，第一轮 | [UTLSA、RGE、DGWE、CE-sum、Full-frame](five/utlsa_core/) · [编码器](five/utlsa_core/encoder.py) · [更新规则](five/utlsa_core/update.py) | [五方法配置](five/configs/config.server8.json) · [学习率选择](five/scripts/select_configuration.py) |
| LibriSpeech100，第二轮 | [UTLSA 与共享代理 ZQ](zq/zqbench/algorithms.py) | [历史参数](zq/configs/fair_whisper.json) · [协议](zq/docs/PROTOCOL.md) |
| LibriSpeech100，第三轮 | [WWYPF、ARO、TimeShuffle](transfer/transferbench/algorithms.py) · [输入准备](transfer/transferbench/preparation.py) | [配置](transfer/configs/three_transfer.json) · [适配说明](transfer/DESIGN.md) |
| VCTK100 | [请求清单](vctk/inputs.json) · [原三法计划](vctk/plan.json) · [四个历史对照的批处理](vctk/batched_legacy.py) | [适配说明](vctk/README.md) · [主表和复核](../results/2026-12-19/README.md) |

Ref-MEPA 的历史方法标识为 `utlsa`。三轮旧实验每条分配 1,500 GPU 秒。新增曲线使用固定代理梯度次数。ZQ、WWYPF、ARO、TimeShuffle 均为共享 Whisper 代理下的研究适配版。各轮在初始化、候选选择、批处理和额外模型使用上存在差异，引用时请保留版本。共享输入来自同一组 100 条已观察的开发请求和独立的 6 条校准请求。

## 一、准备工作目录

使用 Linux、完整 Git 克隆和 Python 3.12。准备脚本通过 `git archive` 读取[本仓库的原始输入版本](https://github.com/Myrtles1203/utlsablackbox/tree/73319d81a492f52602d9fb77f94784b0d28e0cd3)，逐文件检查 [SHA-256](shared_inputs.json)。它会将输入和模型元数据恢复到新工作目录，模型权重另行提供。GitHub 下载的源码 ZIP 不含 Git 历史，浅克隆请先执行 `git fetch origin 73319d81a492f52602d9fb77f94784b0d28e0cd3`。如果已有原始输入，可在准备命令末尾附上 `--assets /path/to/original`，该目录应同时含有 `data/` 与 `configs/model_metadata/`。

```bash
git clone https://github.com/Myrtles1203/utlsablackbox.git
cd utlsablackbox
python3.12 -m venv ../ref-mepa-env
source ../ref-mepa-env/bin/activate
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r methods/native_snr/project/requirements.txt -r methods/native_snr/requirements-quality.txt -r methods/native_snr/requirements-plot.txt
python -B methods/prepare.py native_snr ../ls30-curve
```

若本地已有四个 Whisper 模型，可在最后一条命令后加 `--models /path/to/models.json`。键为 base、small、medium、large-v3，路径以该 JSON 所在目录为基准，格式见[示例](native_snr/project/configs/models.example.json)。准备脚本将路径写入工作目录。已有工作目录不会被覆盖。

## 二、复现生成阶段 SNR 曲线

若没有现成的模型配置，从上一步的仓库根目录执行下列下载命令。下载脚本使用 Hugging Face 并验证固定的文件摘要。也可按[模型指纹](native_snr/project/configs/models.expected.json)准备本地模型。

```bash
python ../ls30-curve/project/scripts/download_models.py --model-root ../whisper-models
```

验证选样结果、CPU 测试与模型。预检不启动生成。重新选样会与已发布的清单逐字节比较。

```bash
cd ../ls30-curve
(cd project && python -B scripts/design_curve.py && python -B -m unittest discover -s tests)
bash start.sh --check-only
```

在上述工作目录执行以下命令启动完整实验。默认按物理编号 0–5 使用六张空闲 GPU，批大小上限为 5。若机器使用不同的编号，请在首次启动前修改工作副本的 `project/configs/curve.json` 中的 devices，记录与原配置的差异。请勿在运行后修改已封存的配置或模型。

```bash
bash start.sh
```

同一目录再次执行可续跑。累计保护上限默认为 100 GPU·h，可通过 `CURVE_GPU_HOURS` 修改。约每分钟保存一次进度。参考运行使用 6 张 RTX 3090，合计 59.11 GPU·h。中间文件约 41 GiB，需另留出模型和结果存储空间。生成全部封存后自动运行留出模型评分和作图。状态见 `status.json` 与 `pipeline.log`，统计与曲线输出到 `analysis/`。在本轮运行完成后，可执行 `python -B curve_explorer.py` 生成交互图。

**公开版变更。** 先前脚本依赖原服务器上的校准目录。发布版改读[脱敏的同一份校准记录](native_snr/prior_calibration.json)，分别保留原始和公开文件的 SHA-256，核对学习率、校准名单及固定参数。附带[正式运行时的源码指纹](native_snr/original_code_snapshot.json)。核心数值实现、模型与 SNR 代码可直接比对。启动入口、路径与分发文件集合有调整，新运行会生成自己的代码指纹。历史 `fair_whisper.json` 仅用来核对上一轮系数，正式曲线的设置以 `curve.json` 为准。

## 三、历史九方法实现

以下准备命令从仓库根目录运行。每个工作目录自成一套程序，可独立选择。复用已验证的四模型映射时使用上面生成的 `models.json`。

```bash
MODELS="$(realpath ../ls30-curve/project/configs/models.json)"
python -B methods/prepare.py five ../ls100-five --models "$MODELS"
python -B methods/prepare.py zq ../ls100-zq --models "$MODELS"
python -B methods/prepare.py transfer ../ls100-transfer --models "$MODELS"
(cd ../ls100-five && python -B scripts/verify_inputs.py && python -B -m unittest discover -s tests && python -B -m unittest engine.test_engine)
(cd ../ls100-zq && python -B -m zqbench verify-inputs && python -B -m unittest discover -s tests)
python -m pip install -r methods/transfer/requirements.txt
(cd ../ls100-transfer && python -B -m transferbench verify-inputs && python -B -m unittest discover -s tests)
```

第三轮另需系统组件 espeak-ng、libsndfile1 及 WavLM 和音素对齐模型。按需选择以下独立的 GPU 启动命令，勿同时占用相同的卡。命令最后的上限参数单位为 GPU·h，原有各阶段的预算规则保存在各轮代码中。

```bash
(cd ../ls100-five && bash scripts/start_8gpu.sh "$PWD/work" 230)
(cd ../ls100-zq && bash scripts/start_6gpu.sh "$PWD/work" 120)
(cd ../ls100-transfer && python scripts/download_auxiliary_models.py --model-root "$PWD/auxiliary-models" && python scripts/verify_models.py && bash scripts/start_8gpu.sh "$PWD/work" 150)
```

五方法的默认配置要求空闲设备。原服务器运行时使用了[允许共享的配置](five/configs/config.server8.shared.json)。按时间停止的实验会随硬件和并发负载产生不同的更新步数。归档分析中的汇总以当时的封存记录为准。

## 来源

[五方法来源](five/NOTICE.md) · [ZQ 来源](zq/NOTICE.md) · [新增三法来源](transfer/NOTICE.md) · [音频许可和变更](../examples/README.md)。各实验包中的历史设计文档可能提到原部署包内的验证日志、旧输出或打包工具，当前 GitHub 版本按本页入口使用。完整审计材料保存在 [ModelScope 数据集](https://modelscope.cn/datasets/myrtles/utlsablackbox)。
