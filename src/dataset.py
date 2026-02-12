from torch.utils.data import Dataset
import torch

class TransDataset(Dataset):
    def __init__(self, src_ids, trg_ids):
        self.src_ids = src_ids
        self.trg_ids = trg_ids

    def __len__(self):
        return len(self.src_ids)

    def __getitem__(self, idx):
        src = torch.tensor(self.src_ids[idx], dtype=torch.long)
        trg = torch.tensor(self.trg_ids[idx], dtype=torch.long)
        return src, trg

