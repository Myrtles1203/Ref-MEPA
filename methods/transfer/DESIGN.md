# 方法身份与冻结协议

## 研究问题

固定本地 Whisper base/small/medium、相同100个源—目标对与解码器，比较三种文献机制在整句定向迁移到 large-v3 上的表现。这里实现的是 Whisper 适配，不声称复现原论文原分数。开发面板身份保持不变，不把重复运行称为新的独立验证。

## WWYPF

来源：[2022作者版本](https://arxiv.org/abs/2209.13523)、[原作者配置固定提交](https://github.com/RaphaelOlivier/asr_transferability/blob/458c193839ecbc818f8f5674f046e878f6ceba3e/attack_configs/cw_tgt_multi.yaml)、[robust_speech 正则源码](https://github.com/RaphaelOlivier/robust_speech/blob/master/robust_speech/adversarial/attacks/cw.py)。

原方案 Wav2Vec2-Large+HuBERT-Large 反传、Data2Vec-Base 验证，本研究映射到 small+medium 反传、base 验证。目标 CE 每例按实际token平均后两代理求和，增加`.1*torch.linalg.vector_norm(delta)`。这对应当前作者代码 `1/const * norm`，不等于论文 Eq.1 的 `c*norm²`。zero init、sign-SGD .0005；dropout .1 在实际 Whisper 模块生效，layerdrop固定0作为架构适配。评估和 base 选样恢复 eval。私有CPU/CUDA随机状态与固定批构成一同封存，随机种子由配置seed与有序pair IDs派生；恢复不依赖其他进程的随机状态。不同批构成的dropout mask可以不同，不声称跨分组逐位同轨迹。

step1及每20个完整更新做 base 目标CE验证并保留最小值，验证成本算入本方法总时间；若预算先截断，不免费执行额外验证。保存的候选与最后轨迹状态可能不同，诊断应记录选择的步骤。只用本地 base 损失选择，不能偷看 large-v3 转录。

## ARO

来源：[ICME2025作者预印本](https://arxiv.org/abs/2503.19591)。未找到来源绑定的作者实现，按原文机制重写。

`L = mean(CE_base, CE_small, CE_medium) + 180 * mean_frame(1-cos(E(x+delta), E(target_audio)))`。冻结 WavLM-base-plus，使用 hidden_states[1]（第一个Transformer block）；对每条真实长度的波形做与该特征提取器一致的可微均值／方差归一化。目标录音特征预缓存并detach，源支必须保留到delta的梯度。目标帧按时间线性插值到源的有效特征帧数，`align_corners=False`；每帧通道余弦距离再平均。

checkpoint、层号和长度处理是本文显式适配选择，原文未充分指定，不依据large-v3反馈搜索。原算法式写sign/I-FGSM而实验段写Adam；本版选择实验段Adam、lr .001。原C&W相关正则细节未充分披露，本版不猜填λ，明确命名 **CE+ARO-adapt** 并使用共同L∞投影。不能称完整C&W+ARO复现。

## Time Shuffle

来源：[AAAI2026正式全文](https://ojs.aaai.org/index.php/AAAI/article/download/40849/44810)。原文TS-p3在每个音素内部把时间切成三段重排，音素顺序不变；原分支加M=3变换分支、w=1/3、sign α=.001、zero init。不是打乱单词／音素顺序，`p`不是随机概率。

原始为非定向CTC损失上升，本版换成三Whisper代理平均目标CE下降；不加momentum。每个对齐音素区间近等分三段并随机排列。索引排列保留梯度并映回原波形；最终交付原时间顺序的`x+delta`，不交付重排语音。

原文未交代音素对齐器，本版用已知干净源转录+独立`facebook/wav2vec2-lv-60-espeak-cv-ft` CPU强制CTC对齐。通过tokenizer/phonemizer取得参考音素，不使用目标文本对齐；Viterbi处理重复音素和blank，再按卷积几何把发射区间映到sample。相邻音素发射区间中点划边界，中间blank和端点blank由邻近音素吸收，覆盖完整源音频。**CTC blank不等于声学静音**，默认没有VAD，也不据blank生成`<sil>`。若显式提供有来源的声学静音标注，算法支持其保持原位。边界是模型推定而非人工真值，应作为适配限制披露。记录全部来源与失败；无有效音素不得退化为等长窗并继续称TS-p3。该模型不接触large-v3。

## 共同计时与选择

全部方法 ε=.05、无幅度归一化的16k mono FLOAT、有效样本内投影、共同FP32/Whisper SDPA/TF32-off。候选生成与小样本校验只能加载三个代理；large-v3留到300项封存后评分。目标录音提供给ARO，WWYPF/TS生成仅用目标文本；这种额外输入权限必须披露。

每对每方法1500秒为同批实际GPU墙时均分的名义轨迹额度；B条同批拥有B×1500秒，不采用相同步数等于同费用的说法。加载、初始化、验证、检查点、失败和恢复都有费用记录。超出最后完整可提交更新的计算计费但不产生免费候选。各卡batch可以不同，同一对三方法用同一卡与固定批构成。忙卡的墙时不是独占FLOPs，各结果保留设备状态／批量／计数供审查。

固定超参先在原6例运行300秒／方法／对诊断：要求有限损失、真实完整更新、可恢复状态及有效波形，不要求都在代理上成功。零代理命中是需要报告的优化边界，不能悄悄换更易样本。100例开始后不根据受测输出改参数或挑checkpoint。

## 分母与分析

全部100请求计入各方法的分母；失败分类为算法失败与基础设施未知，未知不给任意命中标签。输出截断作为未知，原始文本/token IDs完整保留。整句序列使用`re.findall('[a-z0-9]+', raw.lower())`；目标WER为词元Levenshtein距离/目标词数，允许大于1。

按同一源—目标对列双方都中、仅左、仅右、双未中、未知；按完整说话人重采样50,000次，给配对命中率差95%区间。+10pp为延续项目的幅度参考。三项两两对比为探索性，不做未修正的家族显著性断言；discordant speaker不足10或区间退化时给点估计与不足原因。任何未知保留逻辑上下界，不算正式区间。旧100例不升级为独立确认，历史其他方法不同批次结果不直接混入新配对表。
