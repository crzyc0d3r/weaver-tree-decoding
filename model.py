"""Fit the target, then a parallel draft head and a conditional adapter on CPU."""

import torch
from torch import nn
from torch.nn import functional as F

from examples import END, WORDS, corpus, ids, prompt

DIM = 48
DEPTH = 6
MAX_LENGTH = 256


def causal(length):
    return torch.ones(length, length, dtype=torch.bool).tril()


def block(width):
    return nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True)


class Target(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(WORDS), DIM)
        self.position = nn.Embedding(MAX_LENGTH, DIM)
        self.layers = nn.ModuleList([block(DIM), block(DIM)])
        self.head = nn.Linear(DIM, len(WORDS), bias=False)

    def forward(self, tokens, positions, visible):
        x = self.embedding(tokens) + self.position(positions)
        for layer in self.layers:
            x = layer(x, src_mask=~visible)
        return self.head(x), x


class Draft(nn.Module):
    """One projection produces all horizon states from the preceding target pass."""

    def __init__(self):
        super().__init__()
        self.lookahead = nn.Sequential(
            nn.Linear(DIM * 2, 48), nn.GELU(), nn.Linear(48, DEPTH * DIM)
        )

    def forward(self, previous, current):
        return self.lookahead(torch.cat([previous, current], -1)).view(-1, DEPTH, DIM)


class Adapter(nn.Module):
    """Condition residual scores on the shifted draft path, never its future."""

    def __init__(self):
        super().__init__()
        self.context = nn.Linear(2 * DIM, 24)
        self.layer = block(24)
        self.residual = nn.Linear(24, DIM, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, features, history, scores, candidate_weights):
        # History begins with the last emitted token, then the path so far.
        x = self.context(torch.cat([features, history], -1))
        update = self.residual(self.layer(x, src_mask=~causal(x.size(1))))
        return scores + (update.unsqueeze(-2) * candidate_weights).sum(-1)


def fit(module, objective, steps):
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.008)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        optimizer.step()
    module.eval().requires_grad_(False)


def train(seed=13, top_k=4):
    """Teacher-force both examples. No generated tokens are read from this table."""
    torch.manual_seed(seed)
    target, draft, adapter = Target(), Draft(), Adapter()
    rows = corpus()
    length = max(map(len, rows.values()))
    tokens = torch.tensor([ids(row + ["<end>"] * (length + DEPTH - len(row)))
                           for row in rows.values()])
    positions = torch.arange(length - 1)
    visible = causal(len(positions))
    # The first valid loss position predicts the first token of the response.
    valid = torch.stack([(positions >= len(prompt(case)) - 1) & (positions < len(row) - 1)
                         for case, row in rows.items()])

    def teacher():
        return target(tokens[:, :length - 1], positions, visible)

    def next_loss():
        logits, _ = teacher()
        return F.cross_entropy(logits[valid], tokens[:, 1:length][valid])

    fit(target, next_loss, 85)
    _, hidden = teacher()
    # h[i] predicts t[i+1]. Condition on both to draft t[i+2] and beyond.
    spans = tokens[:, 1:].unfold(1, DEPTH + 1, 1)[valid]
    active = spans[:, 0] != END
    spans = spans[active]
    previous = hidden[valid][active]
    history = target.embedding(spans[:, :-1])
    labels = spans[:, 1:]
    live = spans[:, :-1] != END

    def marginal_loss():
        logits = target.head(draft(previous, history[:, 0]))
        return F.cross_entropy(logits[live], labels[live])

    fit(draft, marginal_loss, 22)
    features = draft(previous, history[:, 0])
    scores, candidates = target.head(features).topk(top_k)
    weights = target.head.weight[candidates]
    matches = candidates == labels.unsqueeze(-1)
    covered = live & matches.any(-1)
    ranks = matches.long().argmax(-1)

    def adapter_loss():
        corrected = adapter(features, history, scores, weights)
        return F.cross_entropy(corrected[covered], ranks[covered])

    fit(adapter, adapter_loss, 28)
    return target, draft, adapter
