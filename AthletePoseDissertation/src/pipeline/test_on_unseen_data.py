import torch
import numpy as np
import configparser
from generate_features import generate_features
import sys
import os
sys.path.append(os.path.abspath("src/models"))
from lstm_classifier import LSTMClassifier

from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


# Load Configuration
config = configparser.ConfigParser()
config.read("setup.cfg")

video_root = config["Dataset_Settings"]["VIDEO_ROOT"]
target_frames = 96
normalize = config.getboolean("Dataset_Settings", "NORMALIZE")
 

# Class names
classes = sorted([
    d for d in os.listdir(video_root)
    if os.path.isdir(os.path.join(video_root, d))
])

label_map = {cls: idx for idx, cls in enumerate(classes)}
inv_label_map = {v: k for k, v in label_map.items()}

print("Classes:", inv_label_map)


# Load training mean/std
mean_std_file = "data/processed_v17_96frames/mean_std.npz"

data = np.load(mean_std_file)
mean = data["mean"]
std = data["std"]



# Load trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = LSTMClassifier(
    input_dim=mean.shape[0],
    hidden_dim=256,
    num_layers=2,
    num_classes=len(classes),
    bidirectional=False,
    dropout=0.6,
    use_batchnorm=True
).to(device)


# checkpoint = torch.load("_TriedModel_andTheirHyperparameters/ThirdHyperParameterTuning/best_epoch_9.pt", map_location=device)
checkpoint = torch.load("checkpoints_v17/best_epoch_48.pt", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()



# uniform sampling
def uniform_sample(features, target_frames):
    num_frames = features.shape[0]

    if num_frames == target_frames:
        return features

    if num_frames > target_frames:
        idxs = np.linspace(0, num_frames - 1, target_frames).astype(int)
        return features[idxs]

    pad = np.repeat(features[-1][None, :], target_frames - num_frames, axis=0)
    return np.vstack([features, pad])



# Video Prediction
def predict_single_video(video_path):
    # Generate features temporarly
    temp_path = "data/temp/temp.npy"
    
    try:
        generate_features(video_path, temp_path, target_frames=target_frames)
        features = np.load(temp_path)
    except Exception as e:
        print(f"Skipping {video_path}: Feature generation failed.")
        return -1, None 

    if features.size == 0 or features.shape[0] < target_frames / 2:
        print(f"Skipping {video_path}: Insufficient valid frames.")
        return -1, None
    
    features = uniform_sample(features, target_frames)
    
    # Normalize features
    if normalize:
        features = (features - mean) / std

    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = probs.argmax()

    return pred, probs



# Evaluation Function
def evaluate_unseen_videos(unseen_video_root, class_labels):
    all_targets = []
    all_preds = []
    
    print(f"\n--- Starting Evaluation on {unseen_video_root} ---")

    for cls_name in class_labels: 

        true_label_idx = label_map[cls_name]
        cls_dir = os.path.join(unseen_video_root, cls_name)
        
        if not os.path.isdir(cls_dir):
            print(f"Warning: Directory not found: {cls_dir}")
            continue

        for video_file in os.listdir(cls_dir):
            if video_file.lower().endswith(('.mp4', '.mov', '.avi')):
                video_path = os.path.join(cls_dir, video_file)
                
                # Predict
                pred_idx, probs = predict_single_video(video_path)
                print(pred_idx, probs)

                if pred_idx != -1: 
                    all_targets.append(true_label_idx)
                    all_preds.append(pred_idx)
                    video_names.append(video_file)
                    
                    pred_label = inv_label_map[pred_idx]
                    status = "CORRECT" if pred_idx == true_label_idx else f"WRONG (Predicted: {pred_label})"
                    print(f"  {video_file}: True={cls_name}, Pred={pred_label}, Status={status}")

    if not all_targets:
        print("No successful predictions were made.")
        return

    targets = np.array(all_targets)
    preds = np.array(all_preds)
    
    # Generate Confusion Matrix and Report
    print("\n--- FINAL CLASSIFICATION REPORT ---")
    print(classification_report(targets, preds, target_names=class_labels, digits=4))

    cm = confusion_matrix(targets, preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Greens', 
        xticklabels=class_labels, 
        yticklabels=class_labels
    )
    plt.title('Confusion Matrix: Internet Test Set')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()


if __name__ == "__main__":

    INTERNET_VIDEO_ROOT = 'data/unseen_videos' 

    evaluate_unseen_videos(INTERNET_VIDEO_ROOT, classes)