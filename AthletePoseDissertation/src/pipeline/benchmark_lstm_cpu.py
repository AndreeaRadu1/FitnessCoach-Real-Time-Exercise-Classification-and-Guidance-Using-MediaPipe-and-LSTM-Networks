# To test the LSTM model -> PHONE simulation

import time
import torch
import os
import sys

sys.path.append(os.path.abspath("src2_extrafeatures/models"))
from lstm_classifier import LSTMClassifier



# Configuration
SEQ_LEN = 96
NUM_FEATURES = 17
NUM_CLASSES = 3

HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.6
BIDIRECTIONAL = False
USE_BATCHNORM = True

MODEL_PATH = "exercise_lstm_mobile.pt" 
NUM_RUNS = 200
WARMUP_RUNS = 20


device = torch.device("cpu")

# Load Model
model = torch.jit.load(MODEL_PATH, map_location=device)
model.eval()


# Dummy Input (simulate MediaPipe features)
dummy_input  = torch.randn(1, SEQ_LEN, NUM_FEATURES)

# Warm-up
with torch.no_grad():
    for _ in range(WARMUP_RUNS):
        _ = model(dummy_input )


times = []

with torch.no_grad():
    for _ in range(NUM_RUNS):
        start = time.perf_counter()
        _ = model(dummy_input )
        end = time.perf_counter()
        times.append(end - start)

avg_time = sum(times) / len(times)
fps = 1.0 / avg_time

print(f"Average inference time: {avg_time*1000:.2f} ms")
print(f"Estimated max FPS: {fps:.2f}")
