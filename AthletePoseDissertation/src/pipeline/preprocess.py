import cv2 as cv
import os
import numpy as np
from tqdm import tqdm
import random

class VideoPreprocessing:
    def __init__(self, resize=(640, 360), normalize=True, augument=False, brightness=0.0, rotation=0, target_frames=None, blur_threshold = None):
        self.resize = resize
        self.normalize = normalize
        self.augument = augument
        self.brightness = brightness
        self.rotation = rotation
        self.target_frames = target_frames
        self.blur_threshold = blur_threshold


    def _apply_augumentation(self, frame, do_flip, brightness_factor, rotation_angle):

        # Horizontal flip
        if do_flip:
            frame = cv.flip(frame, 1)

        # Brightness adjustment
        if brightness_factor != 1.0: 
            frame = np.clip(frame * brightness_factor, 0, 255).astype(np.uint8)

        # Rotation
        if rotation_angle != 0:
            h, w = frame.shape[:2]
            M = cv.getRotationMatrix2D((w // 2, h // 2), rotation_angle, 1)
            frame = cv.warpAffine(frame, M, (w, h), borderMode=cv.BORDER_REFLECT_101)
        
        return frame  


    
    # Downsampling or padding frames to target length
    def _uniform_sample(self, frames):
        total_frames = len(frames)
        target_frames = self.target_frames

        if target_frames is None or total_frames == target_frames:
            return frames
        
        if total_frames > target_frames:
            idx = np.linspace(0, total_frames - 1, target_frames, dtype=int)
            return[frames[i] for i in idx]
        else:
            pad_count = target_frames - total_frames

            if frames:
                return frames + [frames[-1]] * pad_count 
            else:
                return []



    def _is_blurry(self, frame):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        variance = cv.Laplacian(gray, cv.CV_64F).var()

        return variance < self.blur_threshold


    def extract_frames(self, path, show_progress=True, max_frames=None):
        cap = cv.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"The video can not be opened: {path}") 
        
        # Augumentation parameters
        do_flip = random.random() < 0.5 if self.augument else False

        brightness_factor = 1.0
        if self.augument and self.brightness > 0:
            brightness_factor = 1 + random.uniform(-self.brightness, self.brightness)

        rotation_angle = 0
        if self.augument and self.rotation > 0:
            rotation_angle = random.uniform(-self.rotation, self.rotation)


        video_fps = cap.get(cv.CAP_PROP_FPS)

        no_of_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if(no_of_frames == 0):
            no_of_frames = 1

        frames = []
        iterator = tqdm(range(no_of_frames), desc="Preprocessing frames") if show_progress else range(no_of_frames)
        count = 0
        skipped = 0

        for _ in iterator:
            ret, frame = cap.read()

            if not ret:
                break

            if self.blur_threshold is not None and self._is_blurry(frame):
                skipped += 1
                continue
            
            # Resize
            if self.resize:
                frame = cv.resize(frame, self.resize)

            # Augment
            if self.augument:  
                frame = self._apply_augumentation(frame, do_flip, brightness_factor, rotation_angle)

            # Normalize
            if self.normalize:
                frame = frame.astype(np.float32) / 255.0

            frames.append(frame)
            count += 1
            if max_frames and count >= max_frames:
                break

        cap.release()

        frames = self._uniform_sample(frames)
        print(f"Processed {len(frames)} frames ({skipped} skipped for blurriness)")

        return np.array(frames), video_fps            
    

    def save_video(self, frames, output_path, fps=30):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        h, w = frames[0].shape[:2]
        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        out = cv.VideoWriter(output_path, fourcc, fps, (w, h))

        for frame in frames:
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            out.write(frame)
        out.release()
