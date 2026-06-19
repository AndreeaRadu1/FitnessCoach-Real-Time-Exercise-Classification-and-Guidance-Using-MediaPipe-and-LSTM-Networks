import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from lstm_classifier import LSTMClassifier

# Wrapper pt date
class SequenceDataset(Dataset):
    def __init__(self, tensor_path=None, X=None, y=None):
        if tensor_path is not None:
            X, y = torch.load(tensor_path)
        self.X = X
        self.y = y


    def __len__(self):
        return self.X.shape[0]


    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# Acuratetea pe batch
def accuracy(preds, targets):
    preds = torch.argmax(preds, dim=1)
    return (preds == targets).float().mean().item()


def train_epoch(model, loader, criterion, optimizer, device, max_grad_norm):
    model.train() # setează modul antrenare
    running_loss = 0.0
    running_acc = 0.0
    n = 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad() # Clear gradients from previous batch
        logits = model(X_batch) # Forward pass
        loss = criterion(logits, y_batch) # Compute loss
        loss.backward() # Compute gradients

        # Gradient clipping -> prevents exploading gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step() # Update weights
        batch_size = X_batch.size(0)
        running_loss += loss.item() * batch_size
        running_acc += accuracy(logits, y_batch) * batch_size
        n += batch_size
    return running_loss / n, running_acc / n



def eval_epoch(model, loader, criterion, device):
    model.eval() # dezactivează dropout/batchnorm training behaviour
    running_loss = 0.0
    running_acc = 0.0
    n = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            batch_size = X_batch.size(0)
            running_loss += loss.item() * batch_size
            running_acc += accuracy(logits, y_batch) * batch_size
            n += batch_size
    return running_loss / n, running_acc / n



def save_checkpoint(state, path):
    torch.save(state, path)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    print(device)

    # Load datasets
    train_ds = SequenceDataset(tensor_path=args.train)
    val_ds = SequenceDataset(tensor_path=args.val)
    test_ds = SequenceDataset(tensor_path=args.test) if args.test else None

    # Create Dataloaders
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0) if test_ds is not None else None


    sample_X, _ = train_ds[0]
    seq_len, feat_dim = sample_X.shape
    num_classes = int(torch.max(train_ds.y).item() + 1)
    # print(num_classes)

    # Instantierea modelului
    model = LSTMClassifier(
        input_dim=feat_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=num_classes,
        bidirectional=args.bidirectional,
        dropout=args.dropout,
        use_batchnorm=args.use_batchnorm,
    ).to(device)

    print(args.bidirectional)

    criterion = nn.CrossEntropyLoss()

    # Optimizer with regularization
    weight_decay = 1e-4
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=weight_decay)

    # OneCycleLR scheduler 
    total_steps = args.epochs * len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=0.3,      
        anneal_strategy='cos', 
        div_factor=25.0,       
        final_div_factor=1e4,  
    )


    max_grad_norm = 1.0

    # TensorBoard
    writer = SummaryWriter(log_dir=args.logdir)

    # Early stopping
    best_val_loss = float('inf')
    epochs_without_improve = 0

    for epoch in range(1, args.epochs+1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, max_grad_norm)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)


        print(f"Epoch {epoch:03d} | Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}")


        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Acc/train', train_acc, epoch)
        writer.add_scalar('Acc/val', val_acc, epoch)

        # LR scheduler update
        scheduler.step(val_loss)

        # Checkpoint + Early stopping
        if val_loss < best_val_loss - args.min_delta:
            best_val_loss = val_loss
            epochs_without_improve = 0
            ckpt_path = os.path.join(args.checkpoint_dir, f"best_epoch_{epoch}.pt")
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, ckpt_path)
            print(f"Saved new best checkpoint: {ckpt_path}")
        else:
            epochs_without_improve += 1
            print(f"No improvement for {epochs_without_improve} epochs")


        if epochs_without_improve >= args.patience:
            print("Early stopping triggered")
            break

    
    if test_loader is not None:
        test_loss, test_acc = eval_epoch(model, test_loader, criterion, device)
        print(f"Test loss {test_loss:.4f} acc {test_acc:.4f}")


    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser() 
    parser.add_argument('--train', type=str, default='data/processed_v17_96frames/train_v17_96frames.pt')
    parser.add_argument('--val', type=str, default='data/processed_v17_96frames/val_v17_96frames.pt')
    parser.add_argument('--test', type=str, default='data/processed_v17_96frames/test_v17_96frames.pt')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16) 
    # parser.add_argument('--lr', type=float, default=2e-4) 
    parser.add_argument('--lr', type=float, default=0.003) 
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--bidirectional', action='store_true', default=False)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--min_delta', type=float, default=1e-4)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints_v17')
    parser.add_argument('--logdir', type=str, default='runs/lstm_v17_96framers/sixthTrial')
    parser.add_argument('--no_cuda', action='store_true', default=False)
    parser.add_argument('--use_batchnorm', action='store_true', default=True)
    args = parser.parse_args()


    main(args)