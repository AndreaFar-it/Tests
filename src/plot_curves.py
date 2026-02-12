import pickle
import matplotlib.pyplot as plt
import json
import os

# Carica hyperparameters
with open("../parameters/hyperparameters.json", "r") as f:
    hyperparams = json.load(f)

parameters = str(hyperparams["emb_dim"]) + "_" + str(hyperparams["hidden_size"]) + "_" + str(hyperparams["num_layers"]) + "_" + str(hyperparams["batch_size"]) + "_" + str(hyperparams["learning_rate"])

# Carica le losses
losses_path = f"../weights/{parameters}_losses.pkl"

if not os.path.exists(losses_path):
    print(f"File {losses_path} non trovato!")
    print("Assicurati di aver completato almeno un'epoca di training.")
    exit(1)

with open(losses_path, "rb") as f:
    losses = pickle.load(f)

train_losses = losses['train']
val_losses = losses['val']

# Plot
plt.figure(figsize=(12, 5))

# Plot 1: Train vs Validation Loss
plt.subplot(1, 2, 1)
epochs = range(1, len(train_losses) + 1)
plt.plot(epochs, train_losses, 'b-o', label='Train Loss', linewidth=2, markersize=4)
plt.plot(epochs, val_losses, 'r-o', label='Validation Loss', linewidth=2, markersize=4)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Training vs Validation Loss', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# Trova il punto di minimo validation loss
best_epoch = val_losses.index(min(val_losses)) + 1
best_val_loss = min(val_losses)
plt.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5, label=f'Best epoch: {best_epoch}')
plt.legend(fontsize=10)

# Plot 2: Differenza Train-Val (segno di overfitting)
plt.subplot(1, 2, 2)
gap = [t - v for t, v in zip(train_losses, val_losses)]
plt.plot(epochs, gap, 'purple', linewidth=2, marker='o', markersize=4)
plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Train Loss - Val Loss', fontsize=12)
plt.title('Overfitting Gap\n(Positivo = Overfitting)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Colora la zona di overfitting
plt.fill_between(epochs, 0, gap, where=[g > 0 for g in gap], alpha=0.3, color='red', label='Overfitting')
plt.fill_between(epochs, 0, gap, where=[g <= 0 for g in gap], alpha=0.3, color='green', label='Underfitting')
plt.legend(fontsize=10)

plt.tight_layout()
plt.savefig('../results/training_curves.png', dpi=300, bbox_inches='tight')
print("Grafico salvato in ../results/training_curves.png")
plt.show()

# Stampa statistiche
print("\n" + "="*60)
print("STATISTICHE DI TRAINING")
print("="*60)
print(f"Numero epoche completate: {len(train_losses)}")
print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Final train loss: {train_losses[-1]:.4f}")
print(f"Final validation loss: {val_losses[-1]:.4f}")
print(f"Final overfitting gap: {gap[-1]:.4f}")
print()

if gap[-1] > 0.5:
    print("⚠️  ATTENZIONE: Gap train-val molto alto!")
    print("   Il modello è in overfitting. Considera:")
    print("   - Aumentare dropout")
    print("   - Ridurre complessità del modello")
    print("   - Aumentare dataset")
elif gap[-1] < -0.2:
    print("⚠️  ATTENZIONE: Gap train-val negativo!")
    print("   Il modello è in underfitting. Considera:")
    print("   - Ridurre dropout")
    print("   - Aumentare complessità del modello")
    print("   - Trainare più a lungo")
else:
    print("✓ Gap train-val ragionevole, buon bilanciamento!")

print("="*60)
