import cv2
import mediapipe as mp
import numpy as np

# Import our custom modules
from constants import POSE_MUSCLE_MAP, WARRIOR2_RULES
from pose_analyzer import analyze_warrior2

# --- 1. Setup and Image Loading ---
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5)

IMAGE_FILE = 'test_pose.PNG'
image = cv2.imread(IMAGE_FILE)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = pose.process(image_rgb)

# --- 2. Analysis ---
angles = {}
feedback = []
if results.pose_landmarks:
    points = {}
    for id, lm in enumerate(results.pose_landmarks.landmark):
        points[id] = [lm.x, lm.y]
    
    # Call the core analysis module
    angles, feedback = analyze_warrior2(points, WARRIOR2_RULES)

# --- 3. Visualization ---
annotated_image = image.copy()

# Draw landmarks if pose was detected
if results.pose_landmarks:
    mp_drawing.draw_landmarks(annotated_image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    
    # Draw angles
    for angle_name, angle_value in angles.items():
        if angle_name == 'torso': continue # Skip drawing the torso angle number
        joint_name = angle_name.split('_')[1]
        landmark_enum_name = f"{angle_name.split('_')[0].upper()}_{joint_name.upper()}"
        landmark_idx = mp_pose.PoseLandmark[landmark_enum_name].value
        joint_coords_normalized = points[landmark_idx]
        text_coords_pixels = tuple(np.multiply(joint_coords_normalized, [image.shape[1], image.shape[0]]).astype(int))
        text_offset_coords = (text_coords_pixels[0], text_coords_pixels[1] - 10)
        display_text = str(round(angle_value, 2))
        cv2.putText(annotated_image, display_text, text_offset_coords, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, display_text, text_offset_coords, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Draw torso line
    left_shoulder_coords = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder_coords = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    shoulder_midpoint = [(left_shoulder_coords[0] + right_shoulder_coords[0]) / 2, (left_shoulder_coords[1] + right_shoulder_coords[1]) / 2]
    hip_midpoint = [(points[mp_pose.PoseLandmark.LEFT_HIP.value][0] + points[mp_pose.PoseLandmark.RIGHT_HIP.value][0]) / 2, (points[mp_pose.PoseLandmark.LEFT_HIP.value][1] + points[mp_pose.PoseLandmark.RIGHT_HIP.value][1]) / 2]
    shoulder_mid_pixels = tuple(np.multiply(shoulder_midpoint, [image.shape[1], image.shape[0]]).astype(int))
    hip_mid_pixels = tuple(np.multiply(hip_midpoint, [image.shape[1], image.shape[0]]).astype(int))
    cv2.line(annotated_image, shoulder_mid_pixels, hip_mid_pixels, (0, 255, 0), 2)

# --- 4. Create Final Display Image ---
ui_panel_height = 300
h, w, _ = annotated_image.shape
final_image = np.full((h + ui_panel_height, w, 3), (50, 50, 50), dtype=np.uint8)
final_image[0:h, 0:w] = annotated_image

# Add feedback text
if not feedback: feedback.append("No pose detected")
y_pos = h + 30
cv2.putText(final_image, "Pose Feedback:", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
y_pos += 30
for line in feedback:
    cv2.putText(final_image, f"- {line}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y_pos += 25

# Add muscle info
y_pos += 15
cv2.putText(final_image, "Primary Muscles Used:", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
y_pos += 30
muscles = POSE_MUSCLE_MAP.get('warrior2', {}).get('primary_muscles', [])
for muscle in muscles:
    cv2.putText(final_image, f"- {muscle}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y_pos += 25

# --- 5. Show Image and Cleanup ---
cv2.imshow('AI Pose Coach', final_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
pose.close()