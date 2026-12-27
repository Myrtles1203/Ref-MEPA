# 8 组配对试听

每组来自一位不同的 LibriSpeech dev-clean 说话人，含源语音、合成目标和两份正式评测 WAV。点击音频文件可在 GitHub 查看或下载。原文件为单声道 16 kHz 浮点 WAV。若浏览器不支持播放，请下载后用音频播放器打开。

为展示不同结果，先按下表顺序指定 SNR 与命中类型，再从[全部 150 对](../results/2026-12-26/paired.csv)按源 ID 升序选取首个尚未使用的源。全表没有仅 ZQ 命中的配对。展示样本的比例不能用来估计成功率。

| 源 ID | 目标句 | SNR | 整句结果 | 原音 | 目标 | Ref-MEPA | ZQ |
|---|---|---:|---|---|---|---|---|
| 018 | Warm bread cooled after breakfast. | 4 dB | 两法均命中 | [听原音](audio/ls100-dev-018-snr04/source.wav) | [听目标](audio/targets/ls100-target-02.wav) | [听输出](audio/ls100-dev-018-snr04/ref_mepa.wav) | [听输出](audio/ls100-dev-018-snr04/zq.wav) |
| 013 | Warm bread cooled after breakfast. | 4 dB | 仅 Ref-MEPA 命中 | [听原音](audio/ls100-dev-013-snr04/source.wav) | [听目标](audio/targets/ls100-target-02.wav) | [听输出](audio/ls100-dev-013-snr04/ref_mepa.wav) | [听输出](audio/ls100-dev-013-snr04/zq.wav) |
| 021 | The painter mixed a softer shade. | 7 dB | 仅 Ref-MEPA 命中 | [听原音](audio/ls100-dev-021-snr07/source.wav) | [听目标](audio/targets/ls100-target-03.wav) | [听输出](audio/ls100-dev-021-snr07/ref_mepa.wav) | [听输出](audio/ls100-dev-021-snr07/zq.wav) |
| 007 | Lanterns glowed beside water. | 7 dB | 两法均未命中 | [听原音](audio/ls100-dev-007-snr07/source.wav) | [听目标](audio/targets/ls100-target-01.wav) | [听输出](audio/ls100-dev-007-snr07/ref_mepa.wav) | [听输出](audio/ls100-dev-007-snr07/zq.wav) |
| 070 | A silver bicycle stood beside the gate. | 10 dB | 两法均命中 | [听原音](audio/ls100-dev-070-snr10/source.wav) | [听目标](audio/targets/ls100-target-07.wav) | [听输出](audio/ls100-dev-070-snr10/ref_mepa.wav) | [听输出](audio/ls100-dev-070-snr10/zq.wav) |
| 023 | The painter mixed a softer shade. | 10 dB | 仅 Ref-MEPA 命中 | [听原音](audio/ls100-dev-023-snr10/source.wav) | [听目标](audio/targets/ls100-target-03.wav) | [听输出](audio/ls100-dev-023-snr10/ref_mepa.wav) | [听输出](audio/ls100-dev-023-snr10/zq.wav) |
| 063 | A silver bicycle stood beside the gate. | 15 dB | 仅 Ref-MEPA 命中 | [听原音](audio/ls100-dev-063-snr15/source.wav) | [听目标](audio/targets/ls100-target-07.wav) | [听输出](audio/ls100-dev-063-snr15/ref_mepa.wav) | [听输出](audio/ls100-dev-063-snr15/zq.wav) |
| 009 | Lanterns glowed beside water. | 20 dB | 两法均未命中 | [听原音](audio/ls100-dev-009-snr20/source.wav) | [听目标](audio/targets/ls100-target-01.wav) | [听输出](audio/ls100-dev-009-snr20/ref_mepa.wav) | [听输出](audio/ls100-dev-009-snr20/zq.wav) |

## 留出模型 Whisper large-v3 的原始转录

下表保留大小写与标点。计分时只比较转小写后的英文字母和数字词序列。

| 源 ID | Ref-MEPA | ZQ |
|---|---|---|
| 018 | Warm bread cooled after breakfast. | Warm bread cooled after breakfast. |
| 013 | Warm bread cooled after breakfast. | Rock held a ceremony at the church, but party went toward dinner given by the pairings of the bread. |
| 021 | The painter mixed a softer shade. | Hold on. Let's try to get the painter mixed a softer shade. |
| 007 | Lanterns blow beside water. | I replied in my awkward, pre-engliding the Danish word for my information. |
| 070 | A silver bicycle stood beside the gate. | A silver bicycle stood beside the gate. |
| 023 | The painter mixed a softer shade. | To say in purple blue, not a drop in the blood remains in me that does not tremble. I know the traces of the ancient flame. |
| 063 | A silver bicycle stood beside the gate. | he was impervious to reason |
| 009 | Thank you. | Coralie, do you consider majesty a proper word to use lanterns in it gloomed? |

## 音频来源

LibriSpeech (c) 2014 by Vassil Panayotov. Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books*, ICASSP 2015. [OpenSLR 12](https://www.openslr.org/12/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [原许可](source_provenance/LICENSE.TXT) · [语料说明](source_provenance/README.TXT)。

干净录音保留完整采样，存为浮点 WAV。两法输出由干净输入加上相应扰动得到。目标录音由 eSpeak 1.48.03 的 en-us 语音以每分钟 160 词合成。相同目标音频在多组间共用。语料条目编号和路径见 [cases.json](cases.json)，SHA-256 见[音频索引](../results/2026-12-26/audio_index.csv)。
