"""数据模块：IMDB 数据集加载、分词，以及“动态填充”批数据组装。"""
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

LABEL2NAME = {0: "消极", 1: "积极"}


def load_imdb(max_samples=None):
    """加载 IMDB 数据集，返回 训练集 / 验证集 / 测试集。

    max_samples 非 None 时，从每类随机抽取样本用于快速实验。
    """
    dataset = load_dataset("imdb")
    train = dataset["train"]
    test = dataset["test"]

    if max_samples is not None:
        train = train.shuffle(seed=42).select(range(min(max_samples, len(train))))
        test = test.shuffle(seed=42).select(range(min(max_samples // 2, len(test))))

    split = train.train_test_split(test_size=0.2, seed=42)
    return split["train"], split["test"], test


def tokenize_dataset(dataset, tokenizer, max_length: int):
    """分词：只做截断、不做填充，填充交由 DataLoader 的 collator 按批动态完成。"""
    def fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=max_length)

    ds = dataset.map(fn, batched=True, remove_columns=["text"])
    return ds.rename_column("label", "labels")


class DynamicPaddingCollator:
    """把每个 batch 填充到该批内最长样本的长度。

    相比“统一填充到 max_length”的固定填充，动态填充能显著减少无效的
    注意力计算，节省显存并加快训练。
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        input_ids = [b["input_ids"] for b in batch]
        masks = [b["attention_mask"] for b in batch]
        labels = [b["labels"] for b in batch]

        max_len = max(len(ids) for ids in input_ids)
        padded_ids, padded_masks = [], []
        for ids, m in zip(input_ids, masks):
            n = max_len - len(ids)
            padded_ids.append(ids + [self.pad_token_id] * n)
            padded_masks.append(m + [0] * n)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def build_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)


def build_dataloaders(train_ds, val_ds, test_ds, cfg, tokenizer):
    collator = DynamicPaddingCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2,
                            shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size * 2,
                             shuffle=False, collate_fn=collator)
    return train_loader, val_loader, test_loader
