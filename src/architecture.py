import torch.nn as nn
import torch
import random

class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        """
        Args:
            src: source sequences [batch_size, src_len]
            trg: target sequences [batch_size, trg_len]
            teacher_forcing_ratio: probabilità di usare il target reale invece della predizione
        """
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        len_voc_it = self.decoder.voc_len

        outputs = torch.zeros(batch_size, trg_len, len_voc_it).to(self.device)
        hidden = self.encoder(src)
        input = trg[:, 0]

        for i in range(1, trg_len):
            output, hidden = self.decoder(input, hidden)
            outputs[:, i] = output

            # Teacher forcing: usa il target reale con probabilità teacher_forcing_ratio
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[:, i] if teacher_force else top1
            
        return outputs
