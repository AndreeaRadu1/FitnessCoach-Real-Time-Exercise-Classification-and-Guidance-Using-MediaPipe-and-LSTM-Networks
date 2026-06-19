import mediapipe as mp
import numpy as np
import cv2 as cv
from tqdm import tqdm
import os

class PoseEstimation:
    def __init__(self, static_image_mode=False, model_complexity=1):
        self.pose = mp.solutions.pose.Pose(
            static_image_mode = static_image_mode,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            enable_segmentation = False,
            model_complexity = model_complexity
            )  
        
    
    def extract_landmarks(self, frames):
        all_landmarks = []
        
        for frame in tqdm(frames, desc="Extracting pose landmarks"):

            #  uint8 for MediaPipe
            if frame.dtype != np.uint8:
                frame_to_use = (frame * 255).astype(np.uint8)
            else:
                frame_to_use = frame.copy()

            # If frame is BGR, convert to RGB
            if frame_to_use.shape[2] == 3:
                image_rgb = cv.cvtColor(frame_to_use, cv.COLOR_BGR2RGB)
            else:
                image_rgb = frame_to_use    

            results = self.pose.process(image_rgb) # perform pose detection
            
            if results.pose_landmarks:
                frame_landmarks = np.array(
                    [[landmark.x, landmark.y, landmark.z] for landmark in results.pose_landmarks.landmark]
                )
            else:
                frame_landmarks = np.zeros((33, 3))


            all_landmarks.append(frame_landmarks)

          
        return np.array(all_landmarks)
    

    def save_landmarks(self, landmarks, output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        np.save(output_path, landmarks)
        print(f"Saved landmarks to {output_path}")