import cv2
import mediapipe as mp
import torch
import numpy as np
from collections import deque
import time
import pyttsx3
import threading
import queue
from real_time_feature_extractor import RealtimeFeatureExtractor
import sys
import os
sys.path.append(os.path.abspath("src2_extrafeatures/models"))
from lstm_classifier import LSTMClassifier

# Configuration 
CHECKPOINT_PATH = '_TriedModel_andTheirHyperparameters_v17_96freames/9_trial_BEST/best_epoch_48.pt'
MEAN_STD_PATH = 'data/processed_v17_96frames/mean_std.npz'

WINDOW_SIZE = 96    # number of frames needed to make a prediction
STRIDE = 12          # how many frames to wait between predictions

NUM_FEATURES = 17
PRED_SMOOTHING = 5  # number of predictions to average for smoother results
CONF_THRESHOLD = 0.70   # the confidence needed to acknowledge a prediction

CLASS_NAMES = ['alternating_v_ups', 'pushup', 'squat']
SKIP_FRAMES = 2         
TARGET_SIZE = (640, 360)

# Params for smoothing the feedback
MIN_VISIBILITY = 0.8          # Minimum visibility that a joint needs to have to be taken into consideration
VISIBILITY_GRACE_FRAMES = 10  # Allow 5 frames of poor visibility before warning

FEATURE_IDX = {
    "LEFT_KNEE": 0,
    "RIGHT_KNEE": 1,
    "LEFT_ELBOW": 2,
    "RIGHT_ELBOW": 3,
    "LEFT_HIP": 4,
    "RIGHT_HIP": 5,
    "LEFT_SHOULDER": 6,
    "RIGHT_SHOULDER": 7,
    "SHOULDER_WIDTH": 8,
    "HIP_WIDTH": 9,
    "TORSO_LEFT": 10,
    "TORSO_RIGHT": 11,
    "LEFT_SHIN": 12,
    "RIGHT_SHIN": 13,
    "TORSO_ANGLE": 14,
    "VERTICAL_DEPTH": 15,
    "VELOCITY": 16,
}


detecting_spoken = False
spoken_in_current_rep = set() 


# Setup

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load Model
model = LSTMClassifier(
    input_dim=NUM_FEATURES,
    hidden_dim=256,
    num_layers=2,
    num_classes=3,
    bidirectional=False,
    dropout=0.6,
    use_batchnorm=True
).to(device)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load Normalization Stats
data = np.load(MEAN_STD_PATH)
mean, std = data['mean'], data['std']

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    enable_segmentation=False,
    model_complexity=1,
    smooth_landmarks=True
)

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# Audio
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 165)
tts_engine.setProperty('volume', 0.9)

voice_enabled = True  
last_spoken_time = 0
SPEAK_COOLDOWN = 0.8

last_pushup_phase = None
last_squat_phase = None
last_vup_phase = None


tts_queue = queue.Queue()


# Exercises
DOWN_THRESHOLD = 120     
GOOD_DEPTH_THRESHOLD = 90  
UP_THRESHOLD = 150  

prev_torso_angle = None

in_transition = False
 

# Buffers
feature_buffer = deque(maxlen=WINDOW_SIZE)          # stores the last 96 features
prediction_buffer = deque(maxlen=PRED_SMOOTHING)    # stores the last 5 predictions for smoothing

# Feature extractor
extractor = RealtimeFeatureExtractor(normalize=True)

# Variables
label = "Warming up..."
prev_label = None
frame_counter = 0
frames_since_inference = 0


# Push-up variables
rep_count = 0
is_down = False
min_elbow_angle = 180

# Squat variables
squat_rep_count = 0
squat_is_down = False
squat_min_knee_angle = 180

# Alternative V-ups variables
vup_rep_count = 0
vup_is_extended = False
vup_max_hip_angle = 0

# Smoothing state
feedback_msg = "Detecting exercise... Keep going!"
color = (255, 255, 255)
last_valid_feedback = "Detecting exercise... Keep going!"
last_valid_color = (255, 255, 255)
frames_with_poor_visibility = 0

# Smoothing buffers
feedback_buffer = deque(maxlen=3)
color_buffer = deque(maxlen=3)
angle_buffer = deque(maxlen=3)




#**************************************************************************************#
#                                       FUNCTIONS
#**************************************************************************************#

# Takes a new angle -> adds it to the buffer -> returns the average of the recent angles
def smooth_angle(new_angle, angle_buffer):

    angle_buffer.append(new_angle)
    return np.mean(angle_buffer)


# Get most common feedback message from recent frames
def get_smoothed_feedback(feedback_buffer, color_buffer):

    if len(feedback_buffer) == 0:
        return "Get ready...", (255, 255, 255)
    
    # Find most common message
    from collections import Counter
    msg_counts = Counter(feedback_buffer)
    most_common_msg = msg_counts.most_common(1)[0][0]
    
    # Find corresponding color
    for i in range(len(feedback_buffer) - 1, -1, -1):
        if feedback_buffer[i] == most_common_msg:
            return most_common_msg, color_buffer[i]
    
    return most_common_msg, color_buffer[-1]


# Deternime if the warnings will be shown in the UI
def should_show_visibility_warning(frames_with_poor_visibility, grace_frames):
    return frames_with_poor_visibility > grace_frames

# Resize the image 
def resize_with_padding(img, target_size):

    h, w = img.shape[:2]
    target_w, target_h = target_size
    
    # Scaling factor
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Resize keeping aspect ratio
    resized = cv2.resize(img, (new_w, new_h))
    
    # Create black canvas
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # Center the image
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas



# Audio
def tts_worker():
    engine = pyttsx3.init()
    engine.setProperty('rate', 165)
    engine.setProperty('volume', 0.9)

    while True:
        text = tts_queue.get()
        if text is None:
            break
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("TTS error:", e)
        tts_queue.task_done()


tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()


def maybe_speak(text, priority=False):
    global last_spoken_time

    if not voice_enabled:
        return

    now = time.time()

    if not priority and (now - last_spoken_time) < SPEAK_COOLDOWN:
        return

    tts_queue.put(text)
    last_spoken_time = now



def coach_movement(exercise, phase):

    global last_pushup_phase, last_squat_phase, last_vup_phase
    global spoken_in_current_rep 
    
    if not voice_enabled:
        return

    if in_transition:
        return
    
    # Only speak when phase changes
    if exercise == 'pushup':
        if phase == last_pushup_phase:
            return
        last_pushup_phase = phase
    elif exercise == 'squat':
        if phase == last_squat_phase:
            return
        last_squat_phase = phase
    elif exercise == 'vup':
        if phase == last_vup_phase:
            return
        last_vup_phase = phase

    if phase in spoken_in_current_rep:
        return
    
    # Phase-specific messages
    messages = {
        'pushup': {
            'good_depth': "Perfect depth, push up", 
            'too_deep': "Too deep, push up",
            'shallow': "Go lower",
        },
        'squat': {
            'good_depth': "Good depth, stand up",
            'too_deep': "Too deep, stand up", 
            'shallow': "Go lower",
            'chest_up': "Keep chest up",
        },
        'vup': {
            'good_tuck': "Good tuck, extend", 
            'extended': "Extended, tuck in",
        }
    }
    
    if exercise in messages and phase in messages[exercise]:
        msg = messages[exercise][phase]
        maybe_speak(msg, priority=True)
        # The message was used in the current rep
        spoken_in_current_rep.add(phase)


def announce_exercise_change(new_exercise):
    exercise_names = {
        'pushup': 'starting pushups',
        'squat': 'starting squats',
        'alternating_v_ups': 'starting v ups'
    }
    
    if new_exercise in exercise_names:
        maybe_speak(exercise_names[new_exercise], priority=True)


def clear_tts_queue():
    while not tts_queue.empty():
        try:
            tts_queue.get_nowait()
            tts_queue.task_done()
        except:
            break



# VIDEO 
cap = cv2.VideoCapture('data/unseen_videos/pushup/2025-12-09 23-31-25 - Trim.mp4')
# cap = cv2.VideoCapture('data/unseen_videos/alternating_v_ups/2025-12-10 00-03-00 - Trim.mp4')
# cap = cv2.VideoCapture('data/unseen_videos/test_pushup_and_squat.mkv')
# cap = cv2.VideoCapture(0)  # Webcam

prev_time = time.time()


# Open video
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = resize_with_padding(frame, TARGET_SIZE)
   
    frame_counter += 1

    # Process every 2 frame
    if frame_counter % SKIP_FRAMES != 0:
        continue

    # Landmark Extraction
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image)
    
    if results.pose_landmarks:
        # Draw landmarks
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )

        # Extract landmarks and visibility
        lm = np.array([[p.x, p.y, p.z] for p in results.pose_landmarks.landmark])
        visibility = np.array([p.visibility for p in results.pose_landmarks.landmark])
        
        # Extract features + normalization
        frame_features_raw = extractor.extract_frame_features(lm)
        frame_features_norm = (frame_features_raw - mean) / (std + 1e-8)
        
        # Add to buffer
        feature_buffer.append(frame_features_norm)
        frames_since_inference += 1

        current_torso_angle = frame_features_raw[FEATURE_IDX["TORSO_ANGLE"]]

        if prev_torso_angle is None:
            prev_torso_angle = current_torso_angle
            delta_torso = 0.0
        else:
            delta_torso = abs(current_torso_angle - prev_torso_angle)
        

        prev_torso_angle = current_torso_angle

        # When Exercise Changes
        if label == "pushup" and delta_torso > 8:
            if not in_transition:

                in_transition = True

                clear_tts_queue()
                spoken_in_current_rep.clear()

                maybe_speak(
                    "Exercise change detected.",
                    priority=True
                )

                feedback_buffer.clear()
                color_buffer.clear()
                angle_buffer.clear()
                prediction_buffer.clear()  
                feature_buffer.clear()    
                last_valid_feedback = ""
                last_valid_color = (255, 255, 255)

                last_pushup_phase = None
                last_squat_phase = None
                last_vup_phase = None

                is_down = False
                min_elbow_angle = 180
                squat_is_down = False
                squat_min_knee_angle = 180
                vup_is_extended = False
                vup_max_hip_angle = 0

                

        # Model inference
        if len(feature_buffer) == WINDOW_SIZE and frames_since_inference >= STRIDE:
            frames_since_inference = 0
            
            input_tensor = torch.tensor(
                np.array(feature_buffer),
                dtype=torch.float32
            ).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.softmax(logits, dim=1)
                conf, pred = torch.max(probs, dim=1)

            if conf.item() > CONF_THRESHOLD:

                prediction_buffer.append((pred.item(), conf.item()))
                
                if len(prediction_buffer) > 0:

                    weighted_votes = {}
                    counts = {}

                    for cls_idx, confidence in prediction_buffer:
                        weighted_votes[cls_idx] = weighted_votes.get(cls_idx, 0) + confidence
                        counts[cls_idx] = counts.get(cls_idx, 0) + 1

                    
                    # average confidence per class
                    avg_votes = {cls: weighted_votes[cls] / counts[cls] for cls in weighted_votes}

                    label_idx = max(avg_votes, key=avg_votes.get)
                    label = CLASS_NAMES[label_idx]

                    
                    # Reset when exercise changes
                    if prev_label and prev_label != label:

                        in_transition = False

                        print(f"Exercise changed: {prev_label} -> {label}")
                        announce_exercise_change(label)

                        # Reset previous exercise state
                        if prev_label == 'pushup':
                            is_down = False
                            min_elbow_angle = 180
                        elif prev_label == 'squat':
                            squat_is_down = False
                            squat_min_knee_angle = 180
                        elif prev_label == 'alternating_v_ups':
                            vup_is_extended = False
                            vup_max_hip_angle = 0
                        
                        # Clear smoothing buffers
                        feedback_buffer.clear()
                        color_buffer.clear()
                        angle_buffer.clear()
                        prediction_buffer.clear()

                        last_valid_feedback = "Get ready..."
                        last_valid_color = (255, 255, 255)

                        frames_with_poor_visibility = 0
                        detecting_spoken = False


                    prev_label = label

            else:
                label = "Low confidence"
                print("Low confidence")
        
        elif len(feature_buffer) < WINDOW_SIZE:
            label = f"Warming up... {len(feature_buffer)}/{WINDOW_SIZE}"

            if not detecting_spoken: 
                maybe_speak("Detecting exercise. Keep going!", priority=True)
                detecting_spoken = True

        if label == "pushup" and in_transition == False:
            # Get elbow angles and visibility
            left_elbow = frame_features_raw[FEATURE_IDX["LEFT_ELBOW"]]
            right_elbow = frame_features_raw[FEATURE_IDX["RIGHT_ELBOW"]]
            left_elbow_vis = visibility[13]
            right_elbow_vis = visibility[14]
            
            # Determine which elbow to use
            can_count_rep = False
            feedback_prefix = ""
            raw_elbow_angle = None
            
            if left_elbow_vis >= MIN_VISIBILITY and right_elbow_vis >= MIN_VISIBILITY:
                raw_elbow_angle = min(left_elbow, right_elbow)
                feedback_prefix = ""
                can_count_rep = True
                frames_with_poor_visibility = 0
                # print(f"L elbow {left_elbow} R elbow {right_elbow}  MIN {raw_elbow_angle}")
            
            elif left_elbow_vis >= MIN_VISIBILITY:
                raw_elbow_angle = left_elbow
                feedback_prefix = "[L] "
                can_count_rep = True
                frames_with_poor_visibility = 0
                
                h, w, _ = frame.shape
                elbow_lm = results.pose_landmarks.landmark[13]
                cx, cy = int(elbow_lm.x * w), int(elbow_lm.y * h)
                cv2.circle(frame, (cx, cy), 20, (255, 255, 0), 3)
            
            elif right_elbow_vis >= MIN_VISIBILITY:
                raw_elbow_angle = right_elbow
                feedback_prefix = "[R] "
                can_count_rep = True
                frames_with_poor_visibility = 0
                
                h, w, _ = frame.shape
                elbow_lm = results.pose_landmarks.landmark[14]
                cx, cy = int(elbow_lm.x * w), int(elbow_lm.y * h)
                cv2.circle(frame, (cx, cy), 20, (255, 255, 0), 3)
            
            else:
                # Poor visibility
                frames_with_poor_visibility += 1
                can_count_rep = False
            
            # Show a warning after 10 consecutive frames of poor visibility
            if not can_count_rep and should_show_visibility_warning(frames_with_poor_visibility, VISIBILITY_GRACE_FRAMES):
                temp_feedback = "Adjust camera - can't see elbows"
                temp_color = (0, 0, 255)
                feedback_buffer.append(temp_feedback)
                color_buffer.append(temp_color)
            
            elif can_count_rep:
                # Smooth the angle 
                elbow_angle = smooth_angle(raw_elbow_angle, angle_buffer)
                # print(f"angle after average: {elbow_angle}")
                
                # Validate angle
                if not (20 <= elbow_angle <= 180):
                    temp_feedback = "Invalid pose"
                    temp_color = (255, 0, 0)
                else:
                    # Pushup logic
                    min_elbow_angle = min(min_elbow_angle, elbow_angle)
                    # print(f"min_elbow_angle = between min_elbow_angle {min_elbow_angle} and elbow_angle {elbow_angle}")
                    
                    if elbow_angle < 70:
                        temp_feedback = feedback_prefix + "Too deep - push up"
                        temp_color = (0, 0, 255)
                        coach_movement('pushup', 'too_deep')
                    elif 70 <= elbow_angle <= 90:
                        temp_feedback = feedback_prefix + "Good depth - push up"
                        temp_color = (0, 255, 0)
                    elif 90 < elbow_angle < 160:
                        if is_down:
                            temp_feedback = feedback_prefix + "Push up"
                        else:
                            temp_feedback = feedback_prefix + "Go deeper"
                            coach_movement('pushup', 'shallow') 
                            
                        temp_color = (0, 255, 255)
                    else:
                        temp_feedback = feedback_prefix + "Go down"
                        temp_color = (255, 255, 255)
                    
                    # Rep detection
                    if elbow_angle < DOWN_THRESHOLD:
                        is_down = True
                    
                    if is_down and elbow_angle > UP_THRESHOLD:
                        rep_count += 1

                        if min_elbow_angle <= GOOD_DEPTH_THRESHOLD:
                            temp_feedback = "Good rep!"
                            temp_color = (0, 255, 0)
                        else:
                            temp_feedback = "Shallow rep!"
                            temp_color = (0, 165, 255)

                        is_down = False
                        min_elbow_angle = 180

                        spoken_in_current_rep.clear() 
                        last_pushup_phase = None
                        
                
                # Add to smoothing buffers
                feedback_buffer.append(temp_feedback)
                color_buffer.append(temp_color)
                
                # Store as last valid
                last_valid_feedback = temp_feedback
                last_valid_color = temp_color
                
                # Highlight visible elbows
                h, w, _ = frame.shape
                if left_elbow_vis >= MIN_VISIBILITY:
                    elbow_lm = results.pose_landmarks.landmark[13]
                    cx, cy = int(elbow_lm.x * w), int(elbow_lm.y * h)
                    cv2.circle(frame, (cx, cy), 10, temp_color, -1)
                if right_elbow_vis >= MIN_VISIBILITY:
                    elbow_lm = results.pose_landmarks.landmark[14]
                    cx, cy = int(elbow_lm.x * w), int(elbow_lm.y * h)
                    cv2.circle(frame, (cx, cy), 10, temp_color, -1)
            
            else:
                # Brief visibility issue - show last valid feedback
                if frames_with_poor_visibility <= VISIBILITY_GRACE_FRAMES:
                    feedback_buffer.append(last_valid_feedback)
                    color_buffer.append(last_valid_color)
        
        elif label == "squat" and in_transition == False:
            left_knee = frame_features_raw[FEATURE_IDX["LEFT_KNEE"]]
            right_knee = frame_features_raw[FEATURE_IDX["RIGHT_KNEE"]]
            left_knee_vis = visibility[25]
            right_knee_vis = visibility[26]
            torso_angle = frame_features_raw[FEATURE_IDX["TORSO_ANGLE"]]
            
            can_count_rep = False
            feedback_prefix = ""
            raw_knee_angle = None
            
            if left_knee_vis >= MIN_VISIBILITY and right_knee_vis >= MIN_VISIBILITY:
                raw_knee_angle = min(left_knee, right_knee)
                can_count_rep = True
                frames_with_poor_visibility = 0
            elif left_knee_vis >= MIN_VISIBILITY:
                raw_knee_angle = left_knee
                feedback_prefix = "[L] "
                can_count_rep = True
                frames_with_poor_visibility = 0
                h, w, _ = frame.shape
                knee_lm = results.pose_landmarks.landmark[25]
                cx, cy = int(knee_lm.x * w), int(knee_lm.y * h)
                cv2.circle(frame, (cx, cy), 20, (255, 255, 0), 3)
            elif right_knee_vis >= MIN_VISIBILITY:
                raw_knee_angle = right_knee
                feedback_prefix = "[R] "
                can_count_rep = True
                frames_with_poor_visibility = 0
                h, w, _ = frame.shape
                knee_lm = results.pose_landmarks.landmark[26]
                cx, cy = int(knee_lm.x * w), int(knee_lm.y * h)
                cv2.circle(frame, (cx, cy), 20, (255, 255, 0), 3)
            else:
                frames_with_poor_visibility += 1
                can_count_rep = False
            
            if not can_count_rep and should_show_visibility_warning(frames_with_poor_visibility, VISIBILITY_GRACE_FRAMES):
                temp_feedback = "Adjust camera - can't see knees"
                temp_color = (0, 0, 255)
                feedback_buffer.append(temp_feedback)
                color_buffer.append(temp_color)
            
            elif can_count_rep:
                knee_angle = smooth_angle(raw_knee_angle, angle_buffer)
                
                if not (20 <= knee_angle <= 180):
                    temp_feedback = "Invalid pose"
                    temp_color = (255, 0, 0)
                else:
                    squat_min_knee_angle = min(squat_min_knee_angle, knee_angle)
                    if knee_angle < 70:
                        temp_feedback = feedback_prefix + "Too deep - stand up"
                        temp_color = (0, 0, 255)
                        coach_movement('squat', 'too_deep')
                    elif 70 <= knee_angle <= 100:
                        temp_feedback = feedback_prefix + "Good depth - stand up"
                        temp_color = (0, 255, 0)
                        # coach_movement('squat', 'good_depth')
                    elif 100 < knee_angle < 160:
                        if squat_is_down:
                            temp_feedback = feedback_prefix + "Stand up"
                        else:
                            temp_feedback = feedback_prefix + "Go deeper"
                            coach_movement('squat', 'shallow')
                        temp_color = (0, 255, 255)
                    else:
                        temp_feedback = feedback_prefix + "Squat down"
                        temp_color = (255, 255, 255)
                    
                    if torso_angle > 50 and knee_angle < 140:
                        temp_feedback += " | Chest up!"
                        if temp_color == (0, 255, 0):
                            temp_color = (0, 255, 255)
                    
                    if knee_angle < 120:
                        squat_is_down = True
                        print("SQAUT is DOWN")
                    
                    if squat_is_down and knee_angle > 160:
                        if squat_min_knee_angle <= 100:
                            squat_rep_count += 1
                            temp_feedback = "Good squat!"
                            temp_color = (0, 255, 0)
                        else:
                            temp_feedback = "Not deep enough!"
                            temp_color = (0, 165, 255)
                        squat_is_down = False
                        squat_min_knee_angle = 180

                        spoken_in_current_rep.clear()
                        last_squat_phase = None
                
                feedback_buffer.append(temp_feedback)
                color_buffer.append(temp_color)
                last_valid_feedback = temp_feedback
                last_valid_color = temp_color
                
                h, w, _ = frame.shape
                if left_knee_vis >= MIN_VISIBILITY:
                    knee_lm = results.pose_landmarks.landmark[25]
                    cx, cy = int(knee_lm.x * w), int(knee_lm.y * h)
                    cv2.circle(frame, (cx, cy), 10, temp_color, -1)
                if right_knee_vis >= MIN_VISIBILITY:
                    knee_lm = results.pose_landmarks.landmark[26]
                    cx, cy = int(knee_lm.x * w), int(knee_lm.y * h)
                    cv2.circle(frame, (cx, cy), 10, temp_color, -1)
            
            else:
                if frames_with_poor_visibility <= VISIBILITY_GRACE_FRAMES:
                    feedback_buffer.append(last_valid_feedback)
                    color_buffer.append(last_valid_color)
        
        elif label == "alternating_v_ups" and in_transition == False:
            left_hip = frame_features_raw[FEATURE_IDX["LEFT_HIP"]]
            right_hip = frame_features_raw[FEATURE_IDX["RIGHT_HIP"]]
            left_hip_vis = visibility[23]
            right_hip_vis = visibility[24]
            
            can_count_rep = False
            feedback_prefix = ""
            raw_hip_angle = None
            
            if left_hip_vis >= MIN_VISIBILITY and right_hip_vis >= MIN_VISIBILITY:
                raw_hip_angle = min(left_hip, right_hip)
                can_count_rep = True
                frames_with_poor_visibility = 0
            elif left_hip_vis >= MIN_VISIBILITY:
                raw_hip_angle = left_hip
                feedback_prefix = "[L] "
                can_count_rep = True
                frames_with_poor_visibility = 0
                h, w, _ = frame.shape
                hip_lm = results.pose_landmarks.landmark[23]
                cx, cy = int(hip_lm.x * w), int(hip_lm.y * h)
                cv2.circle(frame, (cx, cy), 20, (255, 255, 0), 3)
            elif right_hip_vis >= MIN_VISIBILITY:
                raw_hip_angle = right_hip
                feedback_prefix = "[R] "
                can_count_rep = True
                frames_with_poor_visibility = 0
                h, w, _ = frame.shape
                hip_lm = results.pose_landmarks.landmark[24]
                cx, cy = int(hip_lm.x * w), int(hip_lm.y * h)
                cv2.circle(frame, (cx, cy), 20, (255, 255, 0), 3)
            else:
                frames_with_poor_visibility += 1
                can_count_rep = False
            
            if not can_count_rep and should_show_visibility_warning(frames_with_poor_visibility, VISIBILITY_GRACE_FRAMES):
                temp_feedback = "Adjust camera - can't see hips"
                temp_color = (0, 0, 255)
                feedback_buffer.append(temp_feedback)
                color_buffer.append(temp_color)
            
            elif can_count_rep:
                hip_angle = smooth_angle(raw_hip_angle, angle_buffer)
                
                if not (20 <= hip_angle <= 180):
                    temp_feedback = "Invalid pose"
                    temp_color = (255, 0, 0)
                else:
                    vup_max_hip_angle = max(vup_max_hip_angle, hip_angle)
                    
                    if hip_angle < 70:
                        temp_feedback = feedback_prefix + "Good tuck - extend"
                        temp_color = (0, 255, 0)
                        coach_movement('vup', 'good_tuck')
                    elif 70 <= hip_angle < 110:
                        if vup_is_extended:
                            temp_feedback = feedback_prefix + "Tuck in"
                        else:
                            temp_feedback = feedback_prefix + "Extend more"
                        temp_color = (0, 255, 255)
                    else:
                        temp_feedback = feedback_prefix + "Extended - tuck in"
                        temp_color = (0, 255, 0)
                        coach_movement('vup', 'extended')
                    
                    if hip_angle > 110:
                        vup_is_extended = True
                    
                    if vup_is_extended and hip_angle < 70:
                        if vup_max_hip_angle >= 110:
                            vup_rep_count += 1
                            temp_feedback = "Good v-up!"
                            temp_color = (0, 255, 0)
                        else:
                            temp_feedback = "Extend more!"
                            temp_color = (0, 165, 255)
                        vup_is_extended = False
                        vup_max_hip_angle = 0

                        spoken_in_current_rep.clear()
                        last_vup_phase = None
                
                feedback_buffer.append(temp_feedback)
                color_buffer.append(temp_color)
                last_valid_feedback = temp_feedback
                last_valid_color = temp_color
                
                h, w, _ = frame.shape
                if left_hip_vis >= MIN_VISIBILITY:
                    hip_lm = results.pose_landmarks.landmark[23]
                    cx, cy = int(hip_lm.x * w), int(hip_lm.y * h)
                    cv2.circle(frame, (cx, cy), 10, temp_color, -1)
                if right_hip_vis >= MIN_VISIBILITY:
                    hip_lm = results.pose_landmarks.landmark[24]
                    cx, cy = int(hip_lm.x * w), int(hip_lm.y * h)
                    cv2.circle(frame, (cx, cy), 10, temp_color, -1)
            
            else:
                if frames_with_poor_visibility <= VISIBILITY_GRACE_FRAMES:
                    feedback_buffer.append(last_valid_feedback)
                    color_buffer.append(last_valid_color)
        
        else:
            # Reset states when no exercise detected
            is_down = False
            min_elbow_angle = 180
            squat_is_down = False
            squat_min_knee_angle = 180
            vup_is_extended = False
            vup_max_hip_angle = 0
            
            # Keep showing last valid feedback
            if last_valid_feedback:
                feedback_buffer.append(last_valid_feedback)
                color_buffer.append(last_valid_color)
               
    else:
        # No pose detected
        label = "No pose detected"
        feedback_buffer.append("Position yourself in frame")
        color_buffer.append((255, 255, 255))
        prediction_buffer.clear()
        feature_buffer.clear()
        
        last_valid_feedback = "Detecting exercise... Keep going!"

        is_down = False
        squat_is_down = False
        vup_is_extended = False

        detecting_spoken = False

    if in_transition:
        feedback_msg = ""
        color = (255, 255, 255)
    else:
        # Get smoothed feedback to display
        feedback_msg, color = get_smoothed_feedback(feedback_buffer, color_buffer)
    
    # FPS calculation
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time + 1e-6))
    prev_time = curr_time


    # UI OVERLAY
    cv2.putText(frame, f"Exercise: {label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show all rep counts
    cv2.putText(frame, f"Pushups: {rep_count}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
    cv2.putText(frame, f"Squats: {squat_rep_count}", (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
    cv2.putText(frame, f"V-ups: {vup_rep_count}", (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
    
    # Feedback
    cv2.putText(frame, f"Feedback: {feedback_msg}", (10, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # FPS
    cv2.putText(frame, f"FPS: {fps}", (10, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    
    cv2.imshow("Real-Time Exercise Analysis", frame)
    

    # Controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("v"):
        # voice toggle
        voice_enabled = not voice_enabled
        status = "enabled" if voice_enabled else "disabled"
        print(f"Voice coaching {status}")
    elif key == ord("r"):
        # Reset all state
        extractor.reset()
        feature_buffer.clear()
        prediction_buffer.clear()
        
        # Reset exercise states
        rep_count = 0
        is_down = False
        min_elbow_angle = 180
        squat_rep_count = 0
        squat_is_down = False
        squat_min_knee_angle = 180
        vup_rep_count = 0
        vup_is_extended = False
        vup_max_hip_angle = 0
        
        # Reset smoothing buffers
        feedback_buffer.clear()
        color_buffer.clear()
        angle_buffer.clear()
        frames_with_poor_visibility = 0
        
        label = "Reset"
        feedback_msg = "Detecting exercise... Keep going!"
        last_valid_feedback = "Detecting exercise... Keep going!"
        last_valid_color = (255, 255, 255)
        print("All state reset!")
    
    elif key == ord("1"):
        # Reset pushup counter only
        rep_count = 0
        is_down = False
        min_elbow_angle = 180
        print("Pushup counter reset!")
    
    elif key == ord("2"):
        # Reset squat counter only
        squat_rep_count = 0
        squat_is_down = False
        squat_min_knee_angle = 180
        print("Squat counter reset!")
    
    elif key == ord("3"):
        # Reset v-up counter only
        vup_rep_count = 0
        vup_is_extended = False
        vup_max_hip_angle = 0
        print("V-up counter reset!")

cap.release()
cv2.destroyAllWindows()

# Print workout summary
print("\n=== Workout Summary ===")
print(f"Pushups: {rep_count}")
print(f"Squats: {squat_rep_count}")
print(f"V-ups: {vup_rep_count}")
print(f"Total reps: {rep_count + squat_rep_count + vup_rep_count}")