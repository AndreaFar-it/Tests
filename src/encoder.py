import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, emb_dim: int, hidden_size: int, num_layers: int, voc_len: int, dropout: float = 0.3):
        super().__init__()

        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(voc_len, emb_dim)
        self.dropout = nn.Dropout(dropout)
        # Dropout interno al GRU (solo se num_layers > 1)
        self.gru = nn.GRU(emb_dim, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        _, hidden = self.gru(embedded)
        return hidden
