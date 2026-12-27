# VCTK100 的批处理适配

[inputs.json](inputs.json) 对应 100 条正式请求。路径前缀 `/__vctk__` 是原续跑包内的数据根目录占位符。[plan.json](plan.json) 记录最早三法的设计。追加六法分别复用了 LibriSpeech 的四个对照实现与 WWYPF、TimeShuffle 实现。原先已完成的 UTLSA、ZQ 和 ARO 评分继续使用。

这里保留了四个对照的单条实现适配器 [legacy.py](legacy.py) 和批量调用适配器 [batched_legacy.py](batched_legacy.py)。每次模型调用最多合并 5 条，每条保存自己的波形和优化状态。导入路径和历史配置位置调整为本仓库目录。原始文件摘要见 [source_map.json](source_map.json)。

以下命令在仓库根目录执行。使用[方法环境](../README.md)，另外安装 greenlet。一次检查覆盖 100 条输入、九种方法的 900 条判定、两组对照的 200 条判定及四组配置。

```bash
python -m pip install greenlet==3.5.6
python -B methods/check_vctk_adapter.py
python -B scripts/check_vctk100.py --bootstrap
```

本目录用于核对批处理代码、样本和已发表统计。原始 VCTK 的首批三法音频和完整的工作状态不在此目录，无法仅凭这里的文件从头重建历史运行现场。[九方法结果](../../results/2026-12-19/README.md)保留主表口径，[补充统计](../../results/2026-12-20/README.md)列出不同计时规则。更多记录见 [ModelScope](https://modelscope.cn/datasets/myrtles/utlsablackbox) 的 `experiments/vctk100_20261219/`。

语料来自 Yamagishi, Junichi, Christophe Veaux and Kirsten MacDonald (2019). [CSTR VCTK Corpus, version 0.92](https://doi.org/10.7488/ds/2645). University of Edinburgh, CSTR. Copyright © 2019 Junichi Yamagishi. [CC BY 4.0](license_text.txt)。本实验使用 mic1 音频的单声道 16 kHz 版本。
