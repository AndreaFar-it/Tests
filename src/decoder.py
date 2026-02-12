import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self, emb_dim: int, hidden_size: int, num_layers: int, voc_len: int, dropout: float = 0.3):
        super().__init__()

        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.voc_len = voc_len
        self.embedding = nn.Embedding(voc_len, emb_dim)
        self.dropout = nn.Dropout(dropout)
        # Dropout interno al GRU (solo se num_layers > 1)
        self.gru = nn.GRU(emb_dim, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc_out = nn.Linear(hidden_size, voc_len)

    def forward(self, x, hidden):
        x = x.unsqueeze(1)
        embedded = self.dropout(self.embedding(x))
        out, hidden = self.gru(embedded, hidden)
        out = self.dropout(out)
        pred = self.fc_out(out.squeeze(1))
        return pred, hidden
