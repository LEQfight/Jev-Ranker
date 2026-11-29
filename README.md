# Jev-Ranker

Jev-Ranker 在冻结的 StartLux-Decision-v1.1 AutoThink 上做并行测试时扩展。初始概率达到门槛时直接决策，其余输入采样多条推理轨迹。Listwise Ranker 为轨迹打分，返回最高分轨迹的融合分布。

## 核心接口

- `data/decision_data.py` 将 BANKING77、ContractNLI 和 When2Call 转成 `DecisionExample`。BANKING77 传入官方类别顺序（如 HF 数据集的 `features["label"].names`）。ContractNLI 传入官方 split JSON，每个文档与每条假设组成一道三选一题。When2Call 将 MCQ 的 `correct_answer` 映射到四个行动选项，SFT 行用 `action=` 传入已标注的行动类别。旧数据转换接口也可继续使用。
- `generator/startlux.py` 的 `StartLux` 接收本地 AutoThink 模型目录。默认门槛为 0.9，每题采样 8 条轨迹，每条最多 4096 tokens。默认取约 60% 深度处的决策位置表征，可通过 `layer_ratio` 或 `hidden_layer` 覆盖。
- BANKING77 的 77 项通过 StartLux 官方宽 Choice 淘汰规则先选出入围项。门控和采样用同一组入围项，最终概率恢复到原始 77 类顺序。入围前的读出不采集排序特征。
- `generator/sample_res.py` 的 `sample_features` 生成带标签的轨迹特征，`save_features` 和 `load_features` 用于保存和加载缓存。
- `ranker/ranker_structure.py` 提供 `ListwiseRanker` 和 `PointwiseRanker`。Ranker 的 `input_size` 等于 `backbone.hidden_size`。
- `ranker/ranker_train.py` 中，`RankDataset` 默认从融合后的分布取真实选项概率，`train_ranker` 默认用 ListNet KL 训练 Listwise Ranker，用 MSE 训练 Pointwise Ranker。AdamW 默认学习率为 `1e-4`，每步 256 道题。ListNet 的 `tau=0.1` 是可调初值，正式值应在训练侧选定。
- `ranker/ranker_inference.py` 的 `predict` 接收 `DecisionInput`，返回最终概率、选项下标和选中的轨迹。训练和推理的默认融合权重均为 `mix=0.75`。

消融时可用 `RankDataset(samples, reward="binary")`。只取消训练标签的融合时对 `RankDataset` 传 `mix=1.0`，取消推理融合时对 `predict` 传同一参数。旧缓存可以读取。复跑论文主方案需按新门槛和层位置重新提取特征。

When2Call 的训练和测试共同使用四种行动作为选项。公开 SFT 行提供对话与工具，行动标签需由调用方提供。[NVIDIA When2Call 数据说明](https://huggingface.co/datasets/nvidia/When2Call)

在项目根目录使用 Python 3.10 或更新版本。依赖见 `requirements.txt`。

AutoDL 上，代码目录为 `/root/JevRanker`，解释器为 `/root/miniconda3/envs/rjev/bin/python`。模型和数据分别位于 `/root/autodl-tmp/models` 与 `/root/autodl-tmp/datasets`，实验产物可放入 `/root/autodl-tmp/JevRanker`。

实现使用 Transformers 批量采样同题轨迹，随后逐条读取决策概率与特征。循环检测在生成到预算上限后进行。

参考 [Language Ranker](https://github.com/chenhengzh/language_ranker) 和 [StartLux-Decision](https://github.com/StartLuxLabs/StartLux-Decision)。
