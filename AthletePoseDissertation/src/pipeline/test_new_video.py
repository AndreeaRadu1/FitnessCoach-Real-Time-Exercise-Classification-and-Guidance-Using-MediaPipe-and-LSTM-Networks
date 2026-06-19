import torch
import numpy as np
import configparser
from generate_features import generate_features
import sys
import os
sys.path.append(os.path.abspath("src/models"))
from lstm_classifier import LSTMClassifier


feature_map = {
    # Joint angles
    "left_knee_angle": 0,
    "right_knee_angle": 1,
    "left_elbow_angle": 2,
    "right_elbow_angle": 3,
    "left_hip_angle": 4,
    "right_hip_angle": 5,
    "left_shoulder_angle": 6,
    "right_shoulder_angle": 7,
    
    # Distances
    "shoulder_width": 8,
    "hip_width": 9,
    "torso_left_length": 10,
    "torso_right_length": 11,
    "left_knee_to_ankle": 12,
    "right_knee_to_ankle": 13,
    
    # Velocity
    "average_velocity": 14
}



# Load Configuration
config = configparser.ConfigParser()
config.read("setup.cfg")

video_root = config["Dataset_Settings"]["VIDEO_ROOT"]
feature_root = 'data/features_v17_96frames'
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

# print(mean.shape[0])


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
checkpoint = torch.load("_TriedModel_andTheirHyperparameters_v17_96freames/9_trial_BEST/best_epoch_48.pt", map_location=device)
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



# Predict on new video
def predict_video(video_path):
    print(f"\nProcessing: {video_path}")

    # Generate features temporarly
    temp_path = "data/temp/temp.npy"
    generate_features(video_path, temp_path, target_frames=target_frames)

    features = np.load(temp_path)

    # Apply uniform sampling
    features = uniform_sample(features, target_frames)

    # Normalize
    if normalize:
        features = (features - mean) / std

    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = probs.argmax()

    print("Probabilities:", probs)
    print("Predicted class:", inv_label_map[pred])

    return inv_label_map[pred], features


if __name__ == "__main__":
    # result, features = predict_video("data/videos/Adobe Express - wrong_pushupTrim.mp4")
    result, features = predict_video("data/unseen_videos/pushup/2025-12-09 23-32-19 - Trim.mp4")
    # result, features = predict_video("data/unseen_videos/squat/2025-12-09 23-59-53 - Trim.mp4")
    
    print("\nFinal prediction:", result)


    if result  == "pushup":
        real_features = features * std + mean

        left_elbow = real_features[:, feature_map["left_elbow_angle"]]
        right_elbow = real_features[:, feature_map["right_knee_angle"]]
        left_hip = real_features[:, feature_map["left_hip_angle"]]
        right_hip = real_features[:, feature_map["right_hip_angle"]]

        
        min_elbow = min(left_elbow.min(), right_elbow.min())
        max_elbow = max(left_elbow.max(), right_elbow.max())
        print(min_elbow, max_elbow)

        if min_elbow > 100:
            elbow_feedback  = "Arms did not bend enough at bottom"
        elif min_elbow < 70:
            elbow_feedback = "Arms bent too much, be careful!"
        else:
            elbow_feedback  = "Good elbow bend at bottom"

        if max_elbow < 160:
            elbow_top_feedback = "Arms did not fully extend at top"
        else:
            elbow_top_feedback = "Good elbow extension at top"


        print(f"Elbow top: {elbow_top_feedback}")
        print(f"Elbow bottom: {elbow_feedback}")


    
