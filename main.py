"""入口：命令行驱动的完整流程（数据 → 训练 → 评估 → 推理 → 可解释性）。

示例:
    python main.py                                # 快速实验（每类 500 条）
    python main.py --max-samples -1 --epochs 3    # 全量数据训练
"""
import argparse
import json
import os

import torch

from config import Config, seed_everything
from data import build_dataloaders, build_tokenizer, load_imdb, tokenize_dataset
from interpret import integrated_gradients, render_attribution_html
from model import BertSentimentClassifier
from predict import evaluate_test, predict
from trainer import Trainer

DEMO_TEXTS = [
    "This movie is absolutely brilliant! I enjoyed every minute of it.",
    "I really didn't like this movie. It was both boring and predictable.",
    "The acting was great, but the plot was a bit confusing.",
    "I have complex feelings about this movie. Some parts were good, "
    "others not so much.",
    "I watched it for the third time, and it's definitely one of my "
    "favorite movies!",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="BERT-IMDB 情感分类：自研微调管线 + Integrated Gradients 可解释性")
    p.add_argument("--model-name", default="bert-base-uncased", help="预训练模型")
    p.add_argument("--max-length", type=int, default=256, help="序列长度上限")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5, help="学习率")
    p.add_argument("--max-samples", type=int, default=1000,
                   help="训练样本数（每类对半），-1 表示全量")
    p.add_argument("--output-dir", default="outputs", help="输出目录")
    p.add_argument("--no-amp", action="store_true", help="关闭混合精度")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto / cuda / cpu")
    p.add_argument("--skip-interpret", action="store_true", help="跳过可解释性分析")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        max_samples=None if args.max_samples == -1 else args.max_samples,
        output_dir=args.output_dir,
        use_amp=not args.no_amp,
        seed=args.seed,
    )
    seed_everything(cfg.seed)
    device = torch.device(
        args.device if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"设备: {device}")
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 1. 数据：加载 → 分词（动态填充）
    train_ds, val_ds, test_ds = load_imdb(cfg.max_samples)
    tokenizer = build_tokenizer(cfg.model_name)
    train_ds = tokenize_dataset(train_ds, tokenizer, cfg.max_length)
    val_ds = tokenize_dataset(val_ds, tokenizer, cfg.max_length)
    test_ds = tokenize_dataset(test_ds, tokenizer, cfg.max_length)
    print(f"数据: 训练 {len(train_ds)} / 验证 {len(val_ds)} / 测试 {len(test_ds)}")
    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds, cfg, tokenizer)

    # 2. 模型与训练
    model = BertSentimentClassifier(cfg.model_name, num_labels=cfg.num_labels)
    trainer = Trainer(model, train_loader, val_loader, cfg, device)
    history = trainer.fit()
    with open(os.path.join(cfg.output_dir, "train_log.json"),
              "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    model = trainer.load_best()

    # 3. 测试集评估
    print("\n=== 测试集评估 ===")
    print(evaluate_test(model, tokenizer, test_loader, device))

    # 4. 样例预测
    print("=== 样例预测 ===")
    for text, (sent, conf) in zip(
            DEMO_TEXTS, predict(model, tokenizer, DEMO_TEXTS, device, cfg.max_length)):
        print(f"[{sent} | {conf:.3f}] {text[:70]}...")

    # 5. 可解释性分析（Integrated Gradients）
    if not args.skip_interpret:
        print("\n=== Integrated Gradients 归因 ===")
        for text in DEMO_TEXTS[:2]:
            for target in (1, 0):
                tokens, attrs, delta, pred_label, pred_prob = integrated_gradients(
                    model, tokenizer, text, target, device)
                out = os.path.join(
                    cfg.output_dir,
                    f"attribution_t{target}_{abs(hash(text)) % 100000}.html")
                render_attribution_html(tokens, attrs, text, target,
                                        pred_label, pred_prob, delta, out)
                print(f"目标标签 {target}: δ={delta:.3e} → {out}")
    print("完成。")


if __name__ == "__main__":
    main()
