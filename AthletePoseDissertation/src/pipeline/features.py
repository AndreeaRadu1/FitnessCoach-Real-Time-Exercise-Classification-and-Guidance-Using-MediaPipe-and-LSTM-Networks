import numpy as np

class FeatureExtractor:
    def __init__(self, normalize=True, compute_velocities=True):
        self.normalize = normalize
        self.compute_velocities = compute_velocities


    def _angle(self, a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        ba = a - b
        bc = c - b

        cos_angle = np.dot(ba, bc) / (
            np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9
        )
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))

    
    # Center the skeleton relative to the middlepoint between hips => the coordinates will be relative to the person's body (position-invariant)
    def _center_landmarks(self, landmarks):
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        hip_center = (left_hip + right_hip) / 2.0

        if np.all(hip_center == 0):
            # shoulder midpoint
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            hip_center = (left_shoulder + right_shoulder) / 2.0

            if np.all(hip_center == 0):
                # mean of all visible joints
                visible = landmarks[np.any(landmarks != 0, axis=1)]
                if visible.shape[0] > 0:
                    hip_center = np.mean(visible, axis=0)
                else:
                    hip_center = np.zeros(3)
                    
        return landmarks - hip_center


    # Scale skeleton using shoulder width => size invariant features
    def _scale_landmarks(self, landmarks):
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
        scale = shoulder_dist if shoulder_dist > 1e-6 else 1.0
        return landmarks / scale

 
   
    def _compute_joint_angles(self, lm):
        return [
            # Knees
            self._angle(lm[23], lm[25], lm[27]),  # left knee
            self._angle(lm[24], lm[26], lm[28]),  # right knee

            # Elbows
            self._angle(lm[11], lm[13], lm[15]),  # left elbow
            self._angle(lm[12], lm[14], lm[16]),  # right elbow

            # Hips
            self._angle(lm[11], lm[23], lm[25]),  # left hip
            self._angle(lm[12], lm[24], lm[26]),  # right hip

            # Shoulders
            self._angle(lm[13], lm[11], lm[12]),  # left shoulder angle
            self._angle(lm[11], lm[12], lm[14]),  # right shoulder angle
        ]

    
    
    def _compute_distances(self, lm):
        d = lambda a, b: np.linalg.norm(lm[a] - lm[b])

        return [
            d(11, 12),  # shoulders width
            d(23, 24),  # hips width
            d(23, 11),  # torso left
            d(24, 12),  # torso right
            d(25, 27),  # left knee to ankle
            d(26, 28),  # right knee to ankle
        ]
    

    #  Calculate the angle between the right torso and the vertical axis => how much the person's torso is leaning forward or backward
    def _compute_torso_angle_to_vertical(self, lm):

        # Right Shoulder(12), Right Hip(24)
        p_hip = lm[24]
        p_shoulder = lm[12]
        torso_vector = p_shoulder - p_hip
        
        # Vertical vector 
        vertical_vector = np.array([0, 1, 0])
        
        # Calculate angle 
        dot_product = np.dot(torso_vector, vertical_vector)
        magnitude_torso = np.linalg.norm(torso_vector)
        
        cos_angle = dot_product / (magnitude_torso + 1e-9) 
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        
        # Angle: 0 -> perfectly upright, 90 -> parallel to ground
        return np.degrees(np.arccos(cos_angle))
    

    # Calculates the vertical distance between the right hip and right ankle
    def _compute_vertical_depth(self, lm):

        # Right Hip(24), Right Ankle(28)
        p_hip = lm[24]
        p_ankle = lm[28]
        
        vertical_dist = np.abs(p_hip[1] - p_ankle[1])
        
        return vertical_dist
    

    # Compute the movement speed 
    def _compute_velocities(self, landmarks):
        diffs = np.diff(landmarks, axis=0)
        speeds = np.linalg.norm(diffs, axis=2)  
        
        return np.vstack([np.zeros((1, landmarks.shape[1])), speeds])
    

    # Fills missing frames(zeros) where MediaPipe failed to detect a pose
    def _interpolate_missing(self, landmarks):
        num_frames, num_joints, num_dims = landmarks.shape
        lm = landmarks.copy()

        for j in range(num_joints):
            for d in range(num_dims):
                series = lm[:, j, d]

                # Frames that are not zero
                valid = series != 0

                if valid.sum() < 2:
                    # Not enough valid data to interpolate
                    continue

                # Linear interpolation
                lm[:, j, d] = np.interp(
                    np.arange(num_frames),
                    np.arange(num_frames)[valid],
                    series[valid]
                )

        return lm



    def extract_features(self, landmarks):

        # interpolate missing frames
        landmarks = self._interpolate_missing(landmarks)

        num_frames = landmarks.shape[0]
        features = []

        if self.compute_velocities:
            velocities = self._compute_velocities(landmarks)
        else:
            velocities = np.zeros((num_frames, 33))

        for i in range(num_frames):
            lm = landmarks[i]

            # If all frames are 0 => append a zero vector
            if np.all(lm == 0):
                features.append(np.zeros(17)) 
                continue

 
            if self.normalize:
                lm = self._center_landmarks(lm)
                lm = self._scale_landmarks(lm)


            angles = self._compute_joint_angles(lm)
            distances = self._compute_distances(lm)

            torso_angle = self._compute_torso_angle_to_vertical(lm)
            vertical_depth = self._compute_vertical_depth(lm)
            body_axis_features = [torso_angle, vertical_depth]

            vel = np.mean(velocities[i])  # average speed 

            # Final feature vector: 8 angles + 6 distances + 1 average speed
            frame_features = np.array(angles + distances + body_axis_features + [vel])
            features.append(frame_features)

        return np.array(features)


    def save_features(self, features, path):
        np.save(path, features)
        print(f"Features saved to {path}")

    def load_features(self, path):
        return np.load(path)
    
