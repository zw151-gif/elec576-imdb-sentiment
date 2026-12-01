"""Word tokenizer and two-layer BiLSTM shared by training and inference."""
import re
import torch
from torch import nn

words = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]")

class Recurrent(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=0)
        self.rnn = nn.LSTM(100, 48, num_layers=2, dropout=.2, bidirectional=True, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(.2), nn.Linear(96, 2))

    def forward(self, ids):
        hidden, _ = self.rnn(self.embedding(ids))
        mask = ids.ne(0).unsqueeze(-1)
        return self.output((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))
