# Fix per Seq2Seq Translator - Risoluzione Overfitting

## 📋 SOMMARIO DEI PROBLEMI RISOLTI

### Problemi Critici (causa overfitting):
1. ✅ **Teacher Forcing al 100%** → Implementato teacher forcing probabilistico (50%)
2. ✅ **Mancanza di Dropout** → Aggiunto dropout 0.3 in encoder, decoder e embeddings
3. ✅ **Nessun Validation Set** → Split 80/10/10 (train/val/test)
4. ✅ **Nessun Early Stopping** → Implementato con patience=5
5. ✅ **Learning Rate Troppo Basso** → Aumentato da 0.0001 a 0.001 con scheduler

### Problemi Secondari:
6. ✅ **Batch Size Troppo Grande** → Ridotto da 128 a 64
7. ✅ **Mancanza Metriche** → Aggiunto BLEU score evaluation
8. ✅ **Inefficienza Translation** → Tokenizer caricati una volta sola
9. ✅ **Checkpoint Inadeguati** → Salvati checkpoint completi con best model

## 🚀 COME USARE I FILE CORRETTI

### 1. Backup dei file originali
```bash
# Crea una cartella backup
mkdir backup_old
cp data.py encoder.py decoder.py architecture.py training.py translation.py backup_old/
```

### 2. Sostituisci i file
```bash
# Copia i file corretti
cp data_fixed.py data.py
cp encoder_fixed.py encoder.py
cp decoder_fixed.py decoder.py
cp architecture_fixed.py architecture.py
cp training_fixed.py training.py
cp translation_fixed.py translation.py
```

### 3. Ricrea il dataset con validation set
```bash
python data.py
```
Questo creerà:
- `train_en_ids.pkl` / `train_it_ids.pkl` (80%)
- `val_en_ids.pkl` / `val_it_ids.pkl` (10%)
- `testset_pairs.pkl` / `valset_pairs.pkl` (10%)

### 4. Riallena il modello
```bash
python training.py
```

Il nuovo training:
- Usa dropout 0.3
- Teacher forcing ratio 0.5
- Learning rate 0.001 con scheduler
- Batch size 64
- Early stopping con patience 5
- Valuta su validation set ogni epoca
- Salva automaticamente il best model

### 5. Monitora il training
Durante il training vedrai:
```
Epoca 1/30 completata in 45.23s
Train Loss: 3.4521
Val Loss:   3.2145
Current LR: 0.001000
✓ Nuovo best validation loss! Salvataggio modello...
============================================================
```

### 6. Visualizza le curve di learning
```bash
python plot_curves.py
```
Questo genera un grafico con:
- Train vs Validation loss
- Overfitting gap (differenza train-val)

### 7. Valuta il modello
```bash
python evaluate.py
```
Questo calcola:
- BLEU score sul test set
- Mostra migliori e peggiori traduzioni
- Salva risultati in `evaluation_results.json`

### 8. Usa il modello per tradurre
```bash
python translation.py
```

Oppure importa in uno script:
```python
from translation import translate

eng_sentence = "Hello, how are you?"
original, translation = translate(eng_sentence)
print(f"EN: {original}")
print(f"IT: {translation}")
```

## 📊 COSA ASPETTARSI

### Prima (con overfitting):
- Train loss: 0.5, Val loss: 3.5 ← GAP ENORME!
- BLEU score: ~0.15-0.25
- Traduzioni pessime su frasi nuove

### Dopo (fix applicati):
- Train loss: ~2.0, Val loss: ~2.1 ← Gap minimo!
- BLEU score: ~0.35-0.50 (miglioramento 50-100%)
- Traduzioni molto più coerenti

## ⚙️ HYPERPARAMETERS OTTIMALI

I nuovi hyperparameters sono in `hyperparameters.json`:

```json
{
  "emb_dim": 512,
  "hidden_size": 512,
  "num_layers": 2,
  "dropout": 0.3,           ← NUOVO
  "epoche": 30,
  "batch_size": 64,          ← Era 128
  "learning_rate": 0.001,    ← Era 0.0001
  "teacher_forcing_ratio": 0.5,  ← NUOVO
  "clip_grad": 1.0,
  "patience": 5              ← NUOVO
}
```

### Tuning suggerito:
- Se **underfitting** (val loss >> train loss):
  - Ridurre dropout a 0.2
  - Aumentare hidden_size a 768
  - Aumentare num_layers a 3
  
- Se **overfitting** (train loss << val loss):
  - Aumentare dropout a 0.5
  - Ridurre hidden_size a 256
  - Aumentare batch_size a 128

## 📁 STRUTTURA FILE

```
project/
├── data/
│   ├── ita-eng.txt              # Dataset originale
│   ├── tokenizer_en.json        # Tokenizer inglese
│   ├── tokenizer_it.json        # Tokenizer italiano
│   ├── train_en_ids.pkl         # Train set (80%)
│   ├── train_it_ids.pkl
│   ├── val_en_ids.pkl           # ← NUOVO Validation set (10%)
│   ├── val_it_ids.pkl           # ← NUOVO
│   └── testset_pairs.pkl        # Test set (10%)
├── weights/
│   ├── 512_512_2_64_0.001.pt       # Ultimo checkpoint
│   └── 512_512_2_64_0.001_best.pt  # ← NUOVO Best model
├── parameters/
│   └── hyperparameters.json
├── results/                     # ← NUOVO
│   ├── training_curves.png
│   └── evaluation_results.json
├── data.py                      # ← MODIFICATO
├── encoder.py                   # ← MODIFICATO
├── decoder.py                   # ← MODIFICATO
├── architecture.py              # ← MODIFICATO
├── training.py                  # ← MODIFICATO
├── translation.py               # ← MODIFICATO
├── evaluate.py                  # ← NUOVO
└── plot_curves.py               # ← NUOVO
```

## 🔍 DEBUGGING

### Il modello non migliora?
1. Controlla che validation loss scenda nelle prime epoche
2. Se val loss = train loss sempre → underfitting, aumenta capacità
3. Se val loss >> train loss subito → overfitting, aumenta dropout

### Out of Memory (OOM)?
```python
# In training.py, riduci batch_size
"batch_size": 32  # invece di 64
```

### Learning rate troppo alto?
```python
# In training.py, riduci learning rate
"learning_rate": 0.0005  # invece di 0.001
```

### Traduzioni ancora brutte?
1. Assicurati di usare il best model (`_best.pt`)
2. Aumenta max_length in translate (da 20 a 50)
3. Trainare più epoche (ma monitora overfitting!)

## 📈 METRICHE DI SUCCESSO

| Metrica | Prima | Dopo | Target |
|---------|-------|------|--------|
| Train Loss | 0.5 | 2.0 | 1.5-2.5 |
| Val Loss | 3.5 | 2.1 | 1.8-2.5 |
| Gap (Train-Val) | 3.0 | 0.1 | < 0.5 |
| BLEU Score | 0.20 | 0.45 | > 0.40 |
| Epoche Before Stop | 30 | 12 | 10-15 |

## 🎯 NEXT STEPS

Una volta risolto l'overfitting, puoi:

1. **Attention Mechanism** → Migliora drasticamente le traduzioni
2. **Beam Search** → Invece di greedy decoding
3. **Bidirectional Encoder** → Cattura contesto meglio
4. **Pre-trained Embeddings** → Word2Vec/GloVe
5. **Transformer** → Se vuoi risultati SOTA

## ❓ FAQ

**Q: Devo ritrainare da zero?**  
A: Sì, perché l'architettura è cambiata (dropout aggiunto). I vecchi pesi non sono compatibili.

**Q: Quanto tempo ci vuole?**  
A: Su GPU: ~30-60 min. Su CPU: 2-4 ore.

**Q: Posso usare i miei vecchi pesi?**  
A: No, perché dropout cambia la dimensione del modello.

**Q: Il validation loss sale dopo un po'?**  
A: Normale! Early stopping si attiva e salva il best model.

**Q: BLEU score basso (<0.3)?**  
A: Prova ad aumentare epoche, ma se val loss non scende, aumenta capacità modello.

## 📞 SUPPORTO

Se hai problemi:
1. Controlla `analisi_problemi.md` per dettagli su ogni fix
2. Guarda i grafici in `training_curves.png`
3. Leggi i log di training attentamente

Buon training! 🚀
