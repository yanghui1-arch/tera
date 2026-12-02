# TERA 刑事裁判意见生成

基于 Hui Yang、Xiao Wei 的 *TERA: Target-Conditioned Evidence Routing for Criminal Judicial Opinion Generation* 第 III 节。模型输入为案情事实，生成 JSON 裁判意见，其中 `reasoning` 为理由，`sentence_months` 为非负整数月数。

## 训练数据

**训练集使用 CAIL2018（CAIL）。** 服务器输入是 EGC 已有的 `data/learned_v2_screened/experiment.zip`。该包从 CAIL2018 官方 `exercise_contest/data_train.json` 筛选出 4,757 条训练样本和 528 条开发样本，刑期沿用 CAIL 原始定期刑标签。裁判理由及证据角色来自此前的教师模型标注。目标姓名的字面位置和可对齐的角色标签仅用于训练辅助损失。训练脚本复用已准备好的 ZIP，外部标注 API 调用量为 **0**。[CAIL2018 官方项目](https://github.com/china-ai-law-challenge/CAIL2018)

## 实现

| 文件 | 负责内容 |
| --- | --- |
| `corpus.py` | 校验 CAIL 包、样本配对与刑期一致性，构建仅含案情的模型输入及训练标签 |
| `encoding.py` | 对齐事实字符与聊天模板 token，切分可变长事实记忆，独立填充 token、事实和跨度序列 |
| `memory.py` | 实现式 (2)–(8)，包括共享投影、ITE、跨度均值、角色分类、内容注意力与分路读出 |
| `model.py` | 对生成位置施加残差、计算完成段语言建模损失，并提供请求级事实记忆与 KV 缓存解码 |
| `checkpoint.py` | 按实际基座参数量选择训练模式，保存与加载基座或 LoRA、记忆权重和分词器 |
| `train.py` | 服务器输入检查、训练、逐轮开发集损失和最终导出 |

跨度池化使用分段归约。路由先计算每个跨度的三路角色概率，再将其与生成位置的内容权重相乘。三路表示保留各自的概率质量。论文描述了门控残差，本实现将当前查询和三路归属质量输入标量 sigmoid 门，将拼接后的证据表示经零初始化投影加到生成位置的末层隐藏状态。训练采用完成段交叉熵，另加角色交叉熵和目标姓名位置负对数质量损失，两个辅助权重默认均为 0.1。后两项为配合现有 CAIL 标注的工程选择，字面定位与格式检查不提供角色语义准确率。

## 服务器命令

在服务器 `/mnt/yanghui/EGC` 根目录执行。环境使用带 CUDA 的 PyTorch 2.6+，以及 Transformers 5.17 系列、PEFT 0.20 系列、Accelerate、Safetensors。脚本使用一张支持 BF16 的 GPU。基座实际参数量小于 70 亿时全参训练，达到或超过 70 亿时使用 LoRA。默认配置使用 Qwen3-4B、3 轮、种子 42、最大长度 8192、批大小 1、梯度累积 16。

```bash
CUDA_VISIBLE_DEVICES=0 bash tera/train.sh \
  --archive data/learned_v2_screened/experiment.zip \
  --model /mnt/yanghui/models/Qwen/Qwen3-4B \
  --output runs/tera_facts_cail_qwen3_4b_seed42
```

运行目录必须是新路径。导出包含 `artifact/backbone/`、`artifact/tokenizer/`、`artifact/memory.safetensors` 和 `artifact/manifest.json`。若训练完成后需要核查，回传运行目录中的 `status.json`、`run_manifest.json`、`trainer_state.json` 和 `train_metrics.json`。如果失败，回传已有文件及终端报错。输入样本和权重留在服务器。

本目录交付为论文方法的独立实现。当前仅完成离线软件检查，训练、真实模型生成和论文表格复现均未验证。训练脚本的开发集输出为完成段损失。缓存式生成通过 `tera.checkpoint.load_artifact` 和 `tera.model.generate_opinion` 使用。

## 基线和参考方法推理

同一脚本用 `infer` 子命令切换方法。输入有两种形式：

- `--archive data/learned_v2_screened/experiment.zip --split dev` 使用现有 CAIL 开发集。该包的 `test0`、`test1`、`test2` 分别对应 LAIC、PCCD 和 CAIL 测试集。
- `--cases data/cases.jsonl` 使用自备样本。每行至少有字符串 `id` 和 `facts`，法条增强与 LegalChainReasoner 还需要已知 `charge`。兼容上游字段 `justice` 和 `caseCause`。预测时只读取这些输入字段。

| `--method` | 权重和推理协议 |
| --- | --- |
| `tera` | `--model` 指向本目录训练产出的 `artifact/`，使用案情输入和三路记忆 |
| `direct` | `--model` 指向 Llama、Qwen 或对应系列的蒸馏/法律版基座，可加 `--adapter`。只用案情，未给适配器时对指定权重直接解码 |
| `statutory` | 与 Direct 共用生成器，额外通过 `--knowledge` 按给定罪名提供法条。模型使用其聊天模板，旧 Llama 可用纯文本格式 |
| `atts2s` | 双向 GRU 编码、Bahdanau 加性注意力、逐 token GRU 解码。需要适配该实现的 `config.json`、`vocab.json` 和 `model.safetensors`，[AttS2S 原论文](https://arxiv.org/abs/1409.0473) |
| `bart` | `--model` 指向已做 CJOG 任务训练的 BART/mBART 导出目录，[BART 原论文](https://aclanthology.org/2020.acl-main.703/) |
| `bert`、`bert-ft`、`electra` | 使用相应架构的单输出刑期回归检查点，只返回预测月数。BERT 与 BERT-FT 的区别来自各自的权重，二者共享解码代码 |
| `legalchainreasoner` | 给定罪名选三元组，做组件均值嵌入、链内注意力、共享变换、罪名专属变换与门控融合，然后把链向量放在事实向量之前生成。需要原始基座、已训练链编码器及 LoRA、链文件索引，[LegalChainReasoner 论文](https://aclanthology.org/2026.acl-long.1093/) |

AttS2S 检查点的 `config.json` 提供 `embedding_size`、`hidden_size`、`max_input_tokens`。词表为按 ID 排序的 JSON 字符串数组，含 `<pad>`、`<bos>`、`<eos>`、`<unk>`，输入按字切分。权重须匹配 `tera.att_s2s.AttentionSeq2Seq`。AttS2S、BART 和回归器均需要对应任务权重。NeurJudge、ML-LJP、R-Former 依赖其单独的架构和权重，本目录尚未接入这些量刑对照。

### Direct 与 LegalChainReasoner 命令

在服务器 `/mnt/yanghui/EGC` 执行。Direct 示例使用现有 CAIL 开发集和本地 Qwen3-4B。

```bash
CUDA_VISIBLE_DEVICES=0 bash tera/train.sh infer \
  --method direct --archive data/learned_v2_screened/experiment.zip --split dev \
  --model /mnt/yanghui/models/Qwen/Qwen3-4B --output runs/tera_infer_direct_dev
```

LegalChainReasoner 的 `--knowledge` 是罪名索引。索引保存为 `data/lcr_knowledge.json` 时，已准备的公开资源可按下面的结构引用。路径以索引所在目录为基准，链文件每行写作 `前提 -> 情节 -> 结论`。法条增强方法用同一索引结构里的 `statutes` 字符串字段访问法条原文。

```json
{
  "诈骗罪": {"chain_file": "raw/upstream/legal_chain/fraud/chain.txt"},
  "抢劫罪": {"chain_file": "raw/upstream/legal_chain/robbery/chain.txt"}
}
```

使用上述两罪名索引时，`data/cases_lcr.jsonl` 应只含有这两个已知罪名的案情。完整 CAIL 开发集需要该集合涉及的全部罪名资源。公开仓库提供示例链及训练/评测源码，检查点和完整链资源需另外取得。[上游公开仓库](https://github.com/Statistical-NLP-Lab/LegalChainReasoner)

```bash
CUDA_VISIBLE_DEVICES=0 bash tera/train.sh infer \
  --method legalchainreasoner --cases data/cases_lcr.jsonl \
  --model /mnt/yanghui/models/Llama-3.2-3B \
  --checkpoint checkpoints/legalchainreasoner/checkpoint_epoch_0.pt \
  --knowledge data/lcr_knowledge.json --output runs/tera_infer_lcr_cases
```

将示例模型和检查点路径替换为服务器上实际配对的文件。LCR 可读作者脚本导出的含 `model_state_dict` 的 `.pt`，从中加载参与推理的链编码器层与 LoRA。也可读保留层名的链编码器 `.safetensors`，此时同时传入 `--adapter`。LCR 采用参考实现的采样参数，其他生成方法默认贪心。本入口保留完整案情，超出模型上下文时记录失败。比较时可用 `--max-new-tokens` 固定生成预算，并分别记录已知罪名与仅案情的输入协议。论文原表还依赖训练集、检查点及其原始输入处理配置。

各方法写出 `manifest.json`、`predictions.jsonl`、`coverage.json`。回传这三个文件即可核查；若任务中断，回传已有文件及报错。预测保留原始文本，格式错误或超长案例的相应字段为 `null`，覆盖率单独统计。推理脚本调用外部标注 API 的次数为 **0**。这些入口尚未用真实权重在服务器验证。
