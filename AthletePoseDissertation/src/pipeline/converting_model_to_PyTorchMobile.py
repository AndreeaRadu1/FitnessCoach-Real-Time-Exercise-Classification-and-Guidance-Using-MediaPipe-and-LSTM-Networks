import torch
import sys
import os

sys.path.append(os.path.abspath("src/models"))
from lstm_classifier import LSTMClassifier

device = torch.device('cpu') 

NUM_FEATURES = 17
HIDDEN_DIM = 256
NUM_LAYERS = 2
NUM_CLASSES = 3
DROPOUT = 0.6
SEQ_LEN = 96
CHECKPOINT_PATH = '_TriedModel_andTheirHyperparameters_v17_96freames/9_trial_BEST/best_epoch_48.pt'


model = LSTMClassifier(
    input_dim=NUM_FEATURES,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES,
    bidirectional=False,
    dropout=DROPOUT,
    use_batchnorm=True
).to(device)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("Model loaded")

dummy_input = torch.randn(1, SEQ_LEN, NUM_FEATURES)

# Export
with torch.no_grad():
    traced_model = torch.jit.trace(model, dummy_input)

traced_model._save_for_lite_interpreter("exercise_lstm_mobile2.pt")


print("TorchScript model saved: exercise_lstm_mobile2.pt")
