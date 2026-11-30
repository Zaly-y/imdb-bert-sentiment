"""配置模块：所有可调参数集中在一个 Config 数据类中，可被命令行参数覆盖。"""
from dataclasses import dataclass


@dataclass
class Config:
    model_name: str = "bert-base-uncased"   # 预训练模型
    max_length: int = 256                   # 序列长度上限（动态填充下仅为截断阈值）
    batch_size: int = 16
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06              # 学习率线性预热的步数占比
    grad_clip: float = 1.0                  # 梯度裁剪阈值
    max_samples: int = 1000                 # 快速实验的训练样本数；None 表示全量
    val_ratio: float = 0.2                  # 训练集划出验证集的比例
    seed: int = 42
    output_dir: str = "outputs"
    early_stop_patience: int = 3            # 验证损失连续不改善的容忍轮数
    log_steps: int = 25                     # 训练日志打印间隔（步）
    use_amp: bool = True                    # 混合精度训练（GPU 时自动启用）
    num_labels: int = 2


def seed_everything(seed: int) -> None:
    """固定随机种子，保证实验可复现。"""
    import os
    import random
    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
