# 来源、数据及适配声明

本工程由项目已有的便携 Whisper 评测/计费/封存入口扩展，新增文献机制为按公式重新实现。没有把第三方完整代码或模型权重重新打包。模型通过公开模型仓库按固定revision和文件SHA另行获取，请遵循各自许可证。

- LibriSpeech 源录音：dev-clean，CC BY 4.0；[官方数据页](https://www.openslr.org/12)。包内保留原说话人和utterance ID。目标普通英语录音、旧6例均沿用本项目已授权封存材料。
- WWYPF：[arXiv2209.13523](https://arxiv.org/abs/2209.13523)，[作者项目](https://github.com/RaphaelOlivier/asr_transferability)。注意论文平方范数与当前作者代码范数正则的差异，本版选择后者并明确命名。
- ARO：[arXiv2503.19591](https://arxiv.org/abs/2503.19591)。本版为CE+ARO-Whisper-WavLM适配，未声称恢复完整原C&W方案。
- Time Shuffle：[AAAI正式全文](https://ojs.aaai.org/index.php/AAAI/article/download/40849/44810)。本版为TS-p3-targeted-Whisper适配，音素对齐和静音规则为明确补足。
- Whisper：[OpenAI官方模型组织](https://huggingface.co/openai)，权重/processor字节沿用项目现存登记。
- WavLM：[microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus)。
- 音素对齐：[facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)，依赖phonemizer与系统espeak-ng。

原论文的非定向WER、字符差异率或词级目标分数不转写为本包整句命中率；所有新分数来自新原始输出。包内没有凭证、实际设备控制接口或预训练权重。
