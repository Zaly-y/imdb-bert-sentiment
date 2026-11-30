"""模型模块：预训练 BERT 编码器 + 自建分类头。"""
import torch.nn as nn
from transformers import AutoModel


class BertSentimentClassifier(nn.Module):
    """BERT + Dropout + Linear 的情感二分类模型。

    与直接使用 AutoModelForSequenceClassification 不同，这里显式地
    使用 AutoModel 编码器并自建分类头，便于理解与二次扩展；
    forward_from_embeddings 为可解释性模块提供了可微入口。
    """

    def __init__(self, model_name: str, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_labels)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
        )
        pooled = self.dropout(outputs.pooler_output)
        return self.head(pooled)

    @property
    def embeddings(self):
        """词嵌入层，供 Integrated Gradients 计算归因时使用。"""
        return self.encoder.embeddings.word_embeddings

    def forward_from_embeddings(self, embeds, attention_mask=None):
        """从（可微的）词向量出发前向传播，是 Integrated Gradients 的入口。"""
        return self(inputs_embeds=embeds, attention_mask=attention_mask)
