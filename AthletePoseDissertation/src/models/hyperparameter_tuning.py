import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import optuna
from lstm_classifier import LSTMClassifier
from tarin_lstm_withLROptimizer import SequenceDataset, train_epoch, eval_epoch

# Load datasets
train_ds = SequenceDataset(tensor_path='data/processed/train.pt')
val_ds = SequenceDataset(tensor_path='data/processed/val.pt')

def objective(trial):

    hidden_dim = trial.suggest_int("hidden_dim", 32, 512, step=32)
    num_layers = 2 
    # num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.0, 0.6)
    lr = trial.suggest_loguniform("lr", 1e-4, 1e-2)
    bidirectional = trial.suggest_categorical("bidirectional", [True, False])
    use_batchnorm = trial.suggest_categorical("use_batchnorm", [True, False])
    batch_size = trial.suggest_categorical("batch_size", [4, 8, 16, 32])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    sample_X, _ = train_ds[0]
    input_dim = sample_X.shape[1]
    num_classes = int(torch.max(train_ds.y).item() + 1)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMClassifier(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=num_classes,
        bidirectional=bidirectional,
        dropout=dropout,
        use_batchnorm=use_batchnorm
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Train 
    for epoch in range(1, 11):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)

    return val_acc 

# Run the study
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25)  

# Best hyperparameters
print("Best trial:")
trial = study.best_trial
print(f"  Value: {trial.value}")
print("  Params: ")
for key, value in trial.params.items():
    print(f"    {key}: {value}")
