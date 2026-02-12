import time
import torch
import torch.nn as nn
import pickle
from tokenizers import Tokenizer
import tqdm
from encoder import Encoder
from decoder import Decoder
from architecture import EncoderDecoder
from torch.utils.data import DataLoader
from dataset import TransDataset
from torch.nn.utils.rnn import pad_sequence
import json
from torch import optim
import os

hyperparams = {
    "emb_dim": 512,
    "hidden_size": 512,
    "num_layers": 2,
    "dropout": 0.3,
    "epoche": 30,
    "batch_size": 64,  # Ridotto da 128
    "learning_rate": 0.001,  # Aumentato da 0.0001
    "teacher_forcing_ratio": 0.5,  # Nuovo parametro
    "clip_grad": 1.0,
    "patience": 5  # Per early stopping
}

with open("../parameters/hyperparameters.json", "rw") as f:
    json.dump(hyperparameters, f)

parameters = str(hyperparams["emb_dim"]) + "_" + str(hyperparams["hidden_size"]) + "_" + str(hyperparams["num_layers"]) + "_" + str(hyperparams["batch_size"]) + "_" + str(hyperparams["learning_rate"])

def collate_fn(batch):
    src = []
    trg = []

    sos = torch.tensor(vocab_en["<SOS>"], dtype=torch.long)
    eos = torch.tensor(vocab_en["<EOS>"], dtype=torch.long)

    for src_sen, trg_sen in batch:
        src.append(torch.cat([src_sen, eos.unsqueeze(0)], dim=0))
        trg.append(torch.cat([sos.unsqueeze(0), trg_sen, eos.unsqueeze(0)], dim=0))
    
    return pad_sequence(src, True, 0), pad_sequence(trg, True, 0)


tokenizer_en = Tokenizer.from_file("../data/tokenizer_en.json")
tokenizer_it = Tokenizer.from_file("../data/tokenizer_it.json")

# Carica train set
with open("../data/train_en_ids.pkl", "rb") as f:
    train_en_ids = pickle.load(f)

with open("../data/train_it_ids.pkl", "rb") as f:
    train_it_ids = pickle.load(f)

# Carica validation set
with open("../data/val_en_ids.pkl", "rb") as f:
    val_en_ids = pickle.load(f)

with open("../data/val_it_ids.pkl", "rb") as f:
    val_it_ids = pickle.load(f)

with open("../data/tokenizer_en.json", "r") as f:
    vocab_en = json.load(f)["model"]["vocab"]

with open("../data/tokenizer_it.json", "r") as f:
    vocab_it = json.load(f)["model"]["vocab"]

len_vocab_en = len(vocab_en)
len_vocab_it = len(vocab_it)

# Train dataloader
train_dataset = TransDataset(train_en_ids, train_it_ids)
train_loader = DataLoader(dataset=train_dataset, batch_size=hyperparams["batch_size"], shuffle=True, collate_fn=collate_fn)

# Validation dataloader
val_dataset = TransDataset(val_en_ids, val_it_ids)
val_loader = DataLoader(dataset=val_dataset, batch_size=hyperparams["batch_size"], shuffle=False, collate_fn=collate_fn)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

encoder = Encoder(hyperparams["emb_dim"], hyperparams["hidden_size"], hyperparams["num_layers"], len_vocab_en, hyperparams["dropout"])
decoder = Decoder(hyperparams["emb_dim"], hyperparams["hidden_size"], hyperparams["num_layers"], len_vocab_it, hyperparams["dropout"])
model = EncoderDecoder(encoder, decoder, device).to(device)

def init_weights(m):
    for name, param in m.named_parameters():
        if 'weight' in name:
            nn.init.normal_(param.data, mean=0, std=0.01)
        else:
            nn.init.constant_(param.data, 0)

model.apply(init_weights)

print(f"Train phrases: {len(train_en_ids)}")
print(f"Val phrases: {len(val_en_ids)}")
print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")

optimizer = optim.Adam(model.parameters(), lr=hyperparams["learning_rate"])
# Scheduler: riduce il learning rate se validation loss non migliora
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

pad_idx = vocab_en["<PAD>"]
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

# Carica pesi se esistono
weight_path = f"../weights/{parameters}.pt"
start_epoch = 0
best_val_loss = float('inf')

if os.path.exists(weight_path):
    print(f"Caricamento pesi da {weight_path}")
    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"Riprendendo da epoca {start_epoch}, best val loss: {best_val_loss:.4f}")
    else:
        model.load_state_dict(checkpoint)
        print("Pesi caricati (formato vecchio)")
else:
    print("Nessun peso trovato, inizializzazione random")


def evaluate(model, loader, criterion, device):
    """Valuta il modello sul validation set"""
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for batch in loader:
            src, trg = batch
            src = src.to(device)
            trg = trg.to(device)
            
            # Durante validation, NO teacher forcing (usa 0.0)
            out = model(src, trg, teacher_forcing_ratio=0.0)
            
            loss = criterion(out[:, 1:].reshape(-1, out.shape[-1]), trg[:, 1:].reshape(-1))
            epoch_loss += loss.item()
    
    model.train()
    return epoch_loss / len(loader)


def training(model):
    global best_val_loss
    
    start_time = time.time()
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    for epoch in range(start_epoch, hyperparams["epoche"]):
        epoch_loss = 0
        epoch_time = time.time()
        
        model.train()
        progress_bar = tqdm.tqdm(train_loader, desc=f"Epoca {epoch+1}/{hyperparams['epoche']}")
        
        for batch in progress_bar:
            src, trg = batch
            src = src.to(device)
            trg = trg.to(device)

            optimizer.zero_grad()

            # Usa teacher forcing probabilistico
            out = model(src, trg, teacher_forcing_ratio=hyperparams["teacher_forcing_ratio"])
            
            loss = criterion(out[:, 1:].reshape(-1, out.shape[-1]), trg[:, 1:].reshape(-1))
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hyperparams["clip_grad"])
            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calcola train loss media
        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Valuta sul validation set
        avg_val_loss = evaluate(model, val_loader, criterion, device)
        val_losses.append(avg_val_loss)
        
        # Update learning rate scheduler
        scheduler.step(avg_val_loss)
        
        epoch_time_elapsed = time.time() - epoch_time
        print(f"\n{'='*60}")
        print(f"Epoca {epoch+1}/{hyperparams['epoche']} completata in {epoch_time_elapsed:.2f}s")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss:   {avg_val_loss:.4f}")
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Early stopping e salvataggio
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            print(f"✓ Nuovo best validation loss! Salvataggio modello...")
            
            # Salva checkpoint completo
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'best_val_loss': best_val_loss,
                'hyperparams': hyperparams
            }
            torch.save(checkpoint, f"../weights/{parameters}.pt")
            
            # Salva anche best model separatamente
            torch.save(checkpoint, f"../weights/{parameters}_best.pt")
        else:
            patience_counter += 1
            print(f"✗ Val loss non migliorata. Patience: {patience_counter}/{hyperparams['patience']}")
            
            # Salva checkpoint comunque (per poter riprendere)
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'best_val_loss': best_val_loss,
                'hyperparams': hyperparams
            }
            torch.save(checkpoint, f"../weights/{parameters}.pt")
        
        print(f"{'='*60}\n")
        
        # Early stopping
        if patience_counter >= hyperparams['patience']:
            print(f"Early stopping! Nessun miglioramento per {hyperparams['patience']} epoche.")
            break
    
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Training completato in {total_time/60:.2f} minuti")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"{'='*60}")
    
    # Salva le losses per plottare
    with open(f"../weights/{parameters}_losses.pkl", "wb") as f:
        pickle.dump({'train': train_losses, 'val': val_losses}, f)

training(model)
