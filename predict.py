"""推理与评估模块：批量预测、样例演示与测试集分类报告。"""
import torch
from sklearn.metrics import classification_report

from data import LABEL2NAME


def predict(model, tokenizer, texts, device, max_length=256, batch_size=32):
    """批量推理：对任意文本列表输出 [(情感, 置信度), ...]。"""
    model.eval()
    results = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tokenizer(chunk, truncation=True, padding=True,
                        max_length=max_length, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            logits = model(input_ids, mask)
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)
        for j in range(len(chunk)):
            p = preds[j].item()
            results.append((LABEL2NAME[p], round(probs[j][p].item(), 4)))
    return results


def evaluate_test(model, tokenizer, test_loader, device):
    """在带标签的测试集上输出 sklearn 分类报告（含各类指标）。"""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            logits = model(input_ids, mask)
            preds.extend(logits.argmax(-1).cpu().tolist())
            labels.extend(batch["labels"].tolist())
    return classification_report(labels, preds,
                                 target_names=["neg", "pos"], digits=4)
