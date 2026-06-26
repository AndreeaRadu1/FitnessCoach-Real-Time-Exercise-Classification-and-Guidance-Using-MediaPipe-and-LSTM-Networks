import numpy as np
import os

from preprocess import VideoPreprocessing
from pose_estimation import PoseEstimation
from features import FeatureExtractor


def generate_features(video_path, output_path, resize=(640, 360), target_frames=96):

    print("Preprocessing video...")
    pre = VideoPreprocessing(
        resize=resize, 
        normalize=False,
        target_frames = target_frames,
        blur_threshold = 20
    )
    frames, fps = pre.extract_frames(video_path)


    print("Extracting landmarks...")
    pose = PoseEstimation(model_complexity = 2)
    landmarks = pose.extract_landmarks(frames)


    print("Extracting features...")
    extractor = FeatureExtractor(normalize=True, compute_velocities=True)
    features = extractor.extract_features(landmarks)

    print(f"Saving to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, features)

    print("Features successfully generated!")




