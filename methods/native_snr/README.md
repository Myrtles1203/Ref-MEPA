# 生成时固定 SNR 的 LibriSpeech30 实验

[完整环境、输入准备和运行命令](../README.md) · [方法实现](project/zqbench/algorithms.py) · [能量和峰值约束](project/zqbench/snr.py) · [结果与复核](../../results/2026-12-26/README.md)

使用 `methods/prepare.py` 在仓库外准备独立工作目录，然后在工作目录运行 `bash start.sh --check-only`。本轮的参数见 [curve.json](project/configs/curve.json)，每条每档每种方法各用 6,000 次代理梯度。每档均从头生成，封存全部 300 条候选后才启动留出模型评分。

`project/DESIGN.md`、`project/docs/PROTOCOL.md` 记录了早期 ZQ 适配实验。文中按 GPU 秒停止、校准和选择候选的规则仅适用于先前一轮。本轮的选样、调度与分析分别见[选样脚本](project/scripts/design_curve.py)、[启动入口](project/scripts/run_curve.py)和[分析脚本](analyse_curve.py)。
