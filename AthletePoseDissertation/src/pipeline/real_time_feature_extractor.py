import numpy as np
from features import FeatureExtractor

class RealtimeFeatureExtractor:

    def __init__(self, normalize=True):
        self.normalize = normalize
        self.prev_landmarks = None
        
        self.base_extractor = FeatureExtractor(
            normalize=normalize,
            compute_velocities=False 
        )
    
    def extract_frame_features(self, landmarks):

        # Handle missing detection
        if np.all(landmarks == 0):
            self.prev_landmarks = None
            return np.zeros(17)
        
        # Normalize landmarks (center + scale)
        if self.normalize:
            lm = self.base_extractor._center_landmarks(landmarks)
            lm = self.base_extractor._scale_landmarks(lm)
        else:
            lm = landmarks
        
        # Compute features
        angles = self.base_extractor._compute_joint_angles(lm) 
        distances = self.base_extractor._compute_distances(lm)  
        torso_angle = self.base_extractor._compute_torso_angle_to_vertical(lm)
        vertical_depth = self.base_extractor._compute_vertical_depth(lm)
        body_axis_features = [torso_angle, vertical_depth]  
        
        # Compute velocity
        velocity = self._compute_velocity(landmarks)
        
        # Combine all features (8 + 6 + 2 + 1 = 17)
        features = np.array(angles + distances + body_axis_features + [velocity])
        
        return features
    
    def _compute_velocity(self, landmarks):
        if self.prev_landmarks is None:
            velocity = 0.0
        else:
            diff = landmarks - self.prev_landmarks
            speeds = np.linalg.norm(diff, axis=1)  # Per-joint speed
            velocity = np.mean(speeds)  # Average velocity
        
        self.prev_landmarks = landmarks.copy()
        return velocity
    
    def reset(self):
        self.prev_landmarks = None