# Jev-Ranker

保留 StartLux AutoThink 的置信度门控。低置信度输入采样多条 thought，轻量 Ranker 从冻结主干的 hidden states 中为轨迹评分，最高分轨迹参与最终概率融合。

## 核心接口

- `data/decision_data.py` 将数据行转换为 `DecisionExample`。Choice 保留选项顺序，UNFAIR-ToS 每条记录生成八个独立 Noul 问题。
- `generator/startlux.py` 的 `StartLux` 接收本地 AutoThink 模型目录。默认取决策位置的最后一层 hidden state，`hidden_layer` 可覆盖。
- `generator/sample_res.py` 的 `sample_features` 生成带标签的轨迹特征，`save_features` 和 `load_features` 用于保存和加载缓存。
- `ranker/ranker_structure.py` 提供 `ListwiseRanker` 和 `PointwiseRanker`。Ranker 的 `input_size` 等于 `backbone.hidden_size`。
- `ranker/ranker_train.py` 的 `RankDataset` 支持 `probability` 和 `binary` 奖励，`train_ranker` 使用带候选掩码的 MSE 训练。
- `ranker/ranker_inference.py` 的 `predict` 接收 `DecisionInput`，返回最终概率、选项下标和选中的轨迹。

在项目根目录使用 Python 3.10 或更新版本。依赖见 `requirements.txt`。

AutoDL 上，代码目录为 `/root/JevRanker`，解释器为 `/root/miniconda3/envs/rjev/bin/python`。模型和数据分别位于 `/root/autodl-tmp/models` 与 `/root/autodl-tmp/datasets`，实验产物可放入 `/root/autodl-tmp/JevRanker`。

实现使用 Transformers 批量采样同题轨迹，随后逐条读取决策概率与特征。循环检测在生成到预算上限后进行。

参考 [Language Ranker](https://github.com/chenhengzh/language_ranker) 和 [StartLux-Decision](https://github.com/StartLuxLabs/StartLux-Decision)。
