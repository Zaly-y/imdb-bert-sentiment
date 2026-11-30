"""可解释性模块：从零实现 Integrated Gradients，并生成 token 级高亮 HTML。

Integrated Gradients（Sundararajan et al., 2017, arXiv:1703.01365）的核心思想：
把某个 token 的词向量从基线（[PAD] 的词向量）沿直线路径移动到其当前位置，
对路径上的梯度做数值积分，得到的积分值即为该 token 对预测的归因分数。
本模块不依赖任何可解释性工具库，梯度积分直接用 PyTorch autograd 完成。
"""
import html
import os

import torch


def integrated_gradients(model, tokenizer, text, target_label, device,
                         steps=50, max_length=128):
    """计算单个文本对目标标签的 token 级归因。

    返回: (tokens, attributions, delta, pred_label, pred_prob)
      - attributions: 与 tokens 对齐的归因分数（相对值）
      - delta: 完整性误差，数值越小说明积分近似越精确
    """
    model.eval()
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)

    # 基线：全部 token 换成 [PAD] 的词向量
    baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
    with torch.no_grad():
        embeds = model.embeddings(input_ids).detach()
        baseline = model.embeddings(baseline_ids).detach()

    # 沿 基线 → 输入 的直线路径做黎曼积分（steps 个等分点）
    path_grads = torch.zeros_like(embeds)
    for k in range(1, steps + 1):
        alpha = k / steps
        interp = (baseline + alpha * (embeds - baseline)).detach()
        interp.requires_grad_(True)
        logits = model.forward_from_embeddings(interp, mask)
        logits[0, target_label].backward()
        path_grads += interp.grad
        model.zero_grad()

    avg_grad = path_grads / steps
    attributions = ((embeds - baseline) * avg_grad).sum(dim=-1).squeeze(0)

    # 完整性检验与模型预测
    with torch.no_grad():
        logits = model(input_ids, mask)
        probs = torch.softmax(logits, dim=-1)
        pred_label = int(logits.argmax(-1).item())
        pred_prob = float(probs[0, pred_label].item())
        f_baseline = model.forward_from_embeddings(baseline, mask)[0, target_label]
        f_input = model.forward_from_embeddings(embeds, mask)[0, target_label]
        delta = float((f_input - f_baseline) - attributions.sum())

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    return tokens, attributions.cpu().numpy(), delta, pred_label, pred_prob


def render_attribution_html(tokens, attributions, text, target_label,
                            pred_label, pred_prob, delta, out_path):
    """把归因分数渲染为红（正向）/蓝（负向）高亮、深浅随强度的 HTML。"""
    max_abs = float(max(abs(attributions).max(), 1e-8))
    spans = []
    for tok, a in zip(tokens, attributions):
        tok = tok.replace("##", "")
        if tok in ("[PAD]", "[CLS]", "[SEP]"):
            continue
        intensity = min(abs(a) / max_abs, 1.0)
        color = "rgba(220,38,38," if a >= 0 else "rgba(37,99,235,"
        spans.append(
            f'<span style="background-color:{color}{intensity:.2f});'
            f'padding:1px 3px;border-radius:3px;color:#fff;">'
            f'{html.escape(tok)}</span>')

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Integrated Gradients 归因可视化</title></head>
<body style="font-family:sans-serif;max-width:760px;margin:40px auto;line-height:2;">
<h3>Integrated Gradients 归因可视化</h3>
<p><b>文本：</b>{html.escape(text)}</p>
<p><b>预测：</b>{'积极' if pred_label == 1 else '消极'}（置信度 {pred_prob:.3f}）&nbsp;&nbsp;
<b>归因目标标签：</b>{'积极' if target_label == 1 else '消极'}（{target_label}）&nbsp;&nbsp;
<b>完整性误差 δ：</b>{delta:.3e}</p>
<div>{" ".join(spans)}</div>
<p style="color:#666;font-size:13px;">红色：正向贡献；蓝色：负向贡献；颜色越深贡献越大。</p>
</body></html>"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path
