import os
import numpy as np
import torch
import configparser
from sklearn.model_selection import train_test_split
from generate_features import generate_features 


valid_ext = (".mp4", ".mov", ".avi", ".mkv")

# Load Configuration
config = configparser.ConfigParser()
config.read("setup.cfg")

video_root = config["Dataset_Settings"]["VIDEO_ROOT"]
feature_root = 'data/features_v17_96frames'
target_frames = 96
normalize = config.getboolean("Dataset_Settings", "NORMALIZE")
TRAIN_TEST_SPLIT  = config.getfloat("Dataset_Settings", "TRAIN_TEST_SPLIT")
VAL_TEST_SPLIT = config.getfloat("Dataset_Settings", "VAL_TEST_SPLIT")


# Get the classes
classes = sorted([d for d in os.listdir(video_root) if os.path.isdir(os.path.join(video_root, d))])
label_map = {cls: idx for idx, cls in enumerate(classes)}
print('Classes:', label_map)


# Extract features from all videos
for cls in classes:
    class_videos = os.listdir(os.path.join(video_root, cls))
    os.makedirs(os.path.join(feature_root, cls), exist_ok=True)


    for video_file in class_videos:

        if not video_file.lower().endswith(valid_ext):
            continue

        video_path = os.path.join(video_root, cls, video_file)
        base_name, _ = os.path.splitext(video_file)
        output_path = os.path.join(feature_root, cls, base_name + ".npy")

        if not os.path.exists(output_path): # skip if already processed
            generate_features(video_path, output_path, target_frames=target_frames)
            print(f'Processed {video_path} -> {output_path}')


# Load features and labels
dataset = []
labels = []

for cls in classes:
    folder = os.path.join(feature_root, cls)
    for file in os.listdir(folder):
        if file.endswith('.npy'):
            features = np.load(os.path.join(folder, file))
            dataset.append(features)
            labels.append(label_map[cls])


# Uniform sampling 
def uniform_sample(features, target_frames):
    num_frames = features.shape[0]
    if num_frames == target_frames:
        return features
    
    if num_frames > target_frames:
        # Downsample uniformly
        idxs = np.linspace(0, num_frames - 1, target_frames).astype(int)
        return features[idxs]

    # Pad by repeating last frame
    pad_count = target_frames - num_frames
    pad = np.repeat(features[-1][np.newaxis, :], pad_count, axis=0)
    return np.vstack([features, pad])


dataset_uniform = [uniform_sample(f, target_frames) for f in dataset]

# Normalize features
if normalize:
    all_frames = np.vstack(dataset_uniform)
    mean = all_frames.mean(axis=0)
    std = all_frames.std(axis=0)
    dataset_norm = [((f - mean)/std, l) for f, l in zip(dataset_uniform, labels)]

    np.savez("data/processed_v17_96frames/mean_std.npz", mean=mean, std=std)
else:
    dataset_norm = list(zip(dataset_uniform, labels))

# Split into train/val/test
X = [f for f, l in dataset_norm]
y = [l for f, l in dataset_norm]

print(len(X), len(y))


X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=TRAIN_TEST_SPLIT, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=VAL_TEST_SPLIT , stratify=y_temp, random_state=42)

# Convert to PyTorch tensors
X_train_t = torch.tensor(np.stack(X_train), dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_val_t = torch.tensor(np.stack(X_val), dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)
X_test_t = torch.tensor(np.stack(X_test), dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# Save tensors
os.makedirs('data/processed_v17_96frames', exist_ok=True)
torch.save((X_train_t, y_train_t), 'data/processed_v17_96frames/train_v17_96frames.pt')
torch.save((X_val_t, y_val_t), 'data/processed_v17_96frames/val_v17_96frames.pt')
torch.save((X_test_t, y_test_t), 'data/processed_v17_96frames/test_v17_96frames.pt')



print('Train shape:', X_train_t.shape, y_train_t.shape)
print('Validation shape:', X_val_t.shape, y_val_t.shape)
print('Test shape:', X_test_t.shape, y_test_t.shape)