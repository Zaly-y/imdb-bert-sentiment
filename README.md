# BERT-IMDB 情感分类：轻量微调管线 + Integrated Gradients 可解释性

基于 BERT 的 IMDB 影评情感二分类项目。与常见的 "调库 + HuggingFace Trainer" 写法不同，
本项目**手写训练循环**、**自研批数据动态填充**、**从零实现 Integrated Gradients 可解释性算法**，
整体依赖极简（torch / transformers / datasets / scikit-learn），适合作为 NLP 入门的上手项目与学习样例。

## ✨ 特性

- **自研轻量训练管线**：不依赖 `Trainer`，手动实现 AdamW 分组权重衰减、学习率线性预热 + 余弦退火、
  梯度裁剪、混合精度（AMP）与早停（Early Stopping），训练细节完全自控；
- **动态填充（Dynamic Padding）**：每个 batch 只填充到批内最长样本，而非统一填充到 256，
  显著减少无效注意力计算，节省显存、加快训练；
- **自建分类头**：`AutoModel` 编码器 + `Dropout + Linear`，结构透明、便于扩展；
- **从零实现 Integrated Gradients**：梯度积分直接用 PyTorch autograd 完成（不依赖 Captum 等工具库），
  附带完整性误差 δ 检验，并自绘 token 级红蓝高亮的 HTML 可视化；
- **完整评估与工程化**：accuracy / precision / recall / f1 + 混淆矩阵 + sklearn 分类报告；
  CLI 参数、固定随机种子、JSON 训练日志，保证实验可复现。

## 快速开始

```bash
# 1. 安装依赖（Python ≥ 3.10）
pip install -r requirements.txt

# 国内用户建议先设置 HuggingFace 镜像（下载模型与数据集用）：
#   Linux/macOS: export HF_ENDPOINT=https://hf-mirror.com
#   Windows:     set HF_ENDPOINT=https://hf-mirror.com

# 2. 快速实验（每类 500 条训练样本，CPU 约半小时；Colab T4 更快）
python main.py

# 3. 全量数据训练
python main.py --max-samples -1 --epochs 3

# 4. 或者直接打开 tutorial.ipynb 走读完整流程（含文字说明、链接与真实运行输出）
```

训练完成后，`outputs/` 目录包含（已被 .gitignore 忽略，可重新生成）：

| 文件 | 说明 |
| --- | --- |
| `best_model.pt` | 验证损失最优的模型权重 |
| `train_log.json` | 逐轮训练 / 验证指标日志 |
| `attribution_t*.html` | Integrated Gradients token 级归因可视化 |

`examples/` 目录提供了两份可提交的归因可视化样例（见下文）。

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model-name` | `bert-base-uncased` | 预训练模型（可换 distilbert 等） |
| `--max-length` | `256` | 序列长度上限（动态填充下仅为截断阈值） |
| `--batch-size` | `16` | 训练批大小 |
| `--epochs` | `3` | 训练轮数 |
| `--lr` | `2e-5` | 学习率 |
| `--max-samples` | `1000` | 训练样本数（每类对半），`-1` 为全量 |
| `--output-dir` | `outputs` | 输出目录 |
| `--no-amp` | 关闭 | 关闭混合精度 |
| `--seed` | `42` | 随机种子 |
| `--device` | `auto` | `auto` / `cuda` / `cpu` |
| `--skip-interpret` | 关闭 | 跳过可解释性分析 |

## 实测结果（快速实验）

实验设置：每类 500 条训练样本（800 训练 / 200 验证 / 500 测试）、3 轮微调、`bert-base-uncased`、
max_length 256、seed 42；实测环境为 **CPU（AMD Ryzen，torch 2.6.0 CPU 版，Python 3.12）**，
GPU 上运行方式完全一致。

### 训练过程（逐轮验证）

| 轮次 | train_loss | val_loss | val_acc | val_f1 |
| --- | --- | --- | --- | --- |
| 1 | 0.6075 | 0.4094 | 0.8250 | 0.8341 |
| 2 | 0.3151 | 0.2988 | 0.8800 | 0.8667 |
| 3 | 0.1930 | 0.2881 | 0.8950 | 0.8912 |

### 测试集分类报告（500 条）

```
              precision    recall  f1-score   support

         neg     0.8954    0.8425    0.8682       254
         pos     0.8467    0.8984    0.8718       246

    accuracy                         0.8700       500
   macro avg     0.8711    0.8704    0.8700       500
weighted avg     0.8715    0.8700    0.8699       500
```

### 样例预测

```
[积极 | 0.948] This movie is absolutely brilliant! I enjoyed every minute of it.
[消极 | 0.807] I really didn't like this movie. It was both boring and predictable.
[积极 | 0.524] The acting was great, but the plot was a bit confusing.
[消极 | 0.920] I have complex feelings about this movie. Some parts were good, ...
[积极 | 0.938] I watched it for the third time, and it's definitely one of my favorites!
```

情感明确的句子置信度高且全部正确；语义混合的句子置信度仅 0.524（接近随机），符合直觉。

### Integrated Gradients 完整性误差 δ

| 句子 | 目标标签（积极） | 目标标签（消极） |
| --- | --- | --- |
| 句子 1 "This movie is absolutely brilliant! ..." | -2.611e-01 | 5.633e-01 |
| 句子 2 "I really didn't like this movie. ..." | -6.934e-01 | -2.349e-01 |

δ 均在 10⁻¹ 量级，说明 50 步黎曼积分的近似质量良好。
打开 [`examples/attribution_s1_target_pos.html`](examples/attribution_s1_target_pos.html)
可查看模型对 "brilliant" 等情感词的正向归因（红色正向、蓝色负向、颜色越深贡献越大）。

## 目录结构

```
imdb-bert-sentiment/
├── main.py        # 入口：CLI 驱动的完整流程
├── tutorial.ipynb # 教程 Notebook：文字说明 + 链接 + 真实运行输出
├── config.py      # 超参数配置与随机种子固定
├── data.py        # IMDB 加载、分词、动态填充 collator
├── model.py       # BERT + 自建分类头
├── trainer.py     # 手写训练循环（预热+余弦、AMP、早停）
├── predict.py     # 批量推理与测试集分类报告
├── interpret.py   # 自研 Integrated Gradients + HTML 可视化
├── examples/      # 归因可视化样例（HTML）
├── requirements.txt
└── README.md
```

## 参考与致谢

- 数据集：[IMDB 影评数据集](https://ai.stanford.edu/~amaas/data/sentiment/)（Maas et al., 2011），经 HuggingFace `datasets` 加载；
- 模型：[BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)（Devlin et al., 2019）；
- 可解释性算法：[Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365)（Sundararajan et al., 2017）；
- 任务与超参设置参考了课程示例仓库 [iris2hu/nlp-tasks-examples-icip](https://github.com/iris2hu/nlp-tasks-examples-icip) 中的 IMDB-BERT notebook。

本仓库为独立实现：训练循环、数据管线与可解释性算法均从底层编写，
仅在任务设定与超参数上与上述参考保持一致。

## License

[MIT](./LICENSE)
