import cv2
import mediapipe as mp
import numpy as np
import math

# --- 함수 및 설정 (변경 없음) ---
def calculate_angle(a,b,c):
    a = np.array(a); b = np.array(b); c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0: angle = 360-angle
    return angle 

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5)

# --- 이미지 처리 (변경 없음) ---
IMAGE_FILE = 'test_pose.PNG'
image = cv2.imread(IMAGE_FILE)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = pose.process(image_rgb)

# --- 분석 및 시각화 ---
annotated_image = image.copy()
feedback = []

if results.pose_landmarks:
    landmarks = results.pose_landmarks.landmark
    points = {}
    for id, lm in enumerate(results.pose_landmarks.landmark):
        points[id] = [lm.x, lm.y]

    # --- 각도 계산 (변경 없음) ---
    angles = {}
    angles['left_elbow'] = calculate_angle(points[mp_pose.PoseLandmark.LEFT_SHOULDER.value], points[mp_pose.PoseLandmark.LEFT_ELBOW.value], points[mp_pose.PoseLandmark.LEFT_WRIST.value])
    angles['right_elbow'] = calculate_angle(points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value], points[mp_pose.PoseLandmark.RIGHT_ELBOW.value], points[mp_pose.PoseLandmark.RIGHT_WRIST.value])
    angles['left_knee'] = calculate_angle(points[mp_pose.PoseLandmark.LEFT_HIP.value], points[mp_pose.PoseLandmark.LEFT_KNEE.value], points[mp_pose.PoseLandmark.LEFT_ANKLE.value])
    angles['right_knee'] = calculate_angle(points[mp_pose.PoseLandmark.RIGHT_HIP.value], points[mp_pose.PoseLandmark.RIGHT_KNEE.value], points[mp_pose.PoseLandmark.RIGHT_ANKLE.value])
    left_shoulder = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]; left_elbow = points[mp_pose.PoseLandmark.LEFT_ELBOW.value]; left_shoulder_vertical = [left_shoulder[0], left_shoulder[1] + 0.1]
    angles['left_shoulder'] = calculate_angle(left_shoulder_vertical, left_shoulder, left_elbow)
    right_shoulder = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]; right_elbow = points[mp_pose.PoseLandmark.RIGHT_ELBOW.value]; right_shoulder_vertical = [right_shoulder[0], right_shoulder[1] + 0.1]
    angles['right_shoulder'] = calculate_angle(right_shoulder_vertical, right_shoulder, right_elbow)
    
    # --- 자세 평가 ---
    
    # 1. 방향 탐지 및 중심점 계산 ### <-- 핵심 수정사항
    nose = points[mp_pose.PoseLandmark.NOSE.value]
    left_shoulder_coords = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder_coords = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    shoulder_midpoint = [(left_shoulder_coords[0] + right_shoulder_coords[0]) / 2, (left_shoulder_coords[1] + right_shoulder_coords[1]) / 2]
    
    if nose[0] < shoulder_midpoint[0]:
        pose_orientation = 'left'
    else:
        pose_orientation = 'right'

    # 2. 무릎 평가 (변경 없음)
    if angles['left_knee'] < angles['right_knee']: front_knee_angle = angles['left_knee']; back_knee_angle = angles['right_knee']
    else: front_knee_angle = angles['right_knee']; back_knee_angle = angles['left_knee']
    if front_knee_angle > 115: feedback.append("Front knee: Bend more")
    elif front_knee_angle < 85: feedback.append("Front knee: Over-bent")
    else: feedback.append("Front knee: Good")
    if back_knee_angle < 160: feedback.append("Back knee: Straighten more")
    else: feedback.append("Back knee: Good")
    
    # 3. 어깨 평가 (변경 없음)
    if angles['left_shoulder'] < 80 or angles['right_shoulder'] < 80: feedback.append("Shoulders: Raise arms higher")
    elif angles['left_shoulder'] > 110 or angles['right_shoulder'] > 110: feedback.append("Shoulders: Lower arms slightly")
    else: feedback.append("Shoulders: Good")

    # 4. 몸통 평가 (수정된 shoulder_midpoint 사용)
    hip_midpoint = [(points[mp_pose.PoseLandmark.LEFT_HIP.value][0] + points[mp_pose.PoseLandmark.RIGHT_HIP.value][0]) / 2, (points[mp_pose.PoseLandmark.LEFT_HIP.value][1] + points[mp_pose.PoseLandmark.RIGHT_HIP.value][1]) / 2]
    torso_vertical_point = [shoulder_midpoint[0], shoulder_midpoint[1] - 1]
    torso_angle = calculate_angle(hip_midpoint, shoulder_midpoint, torso_vertical_point)

    if torso_angle > 10:
        is_leaning_left = hip_midpoint[0] > shoulder_midpoint[0]
        if pose_orientation == 'left':
            if is_leaning_left: feedback.append("Torso: Lean back to center")
            else: feedback.append("Torso: Lean forward to center")
        else:
            if is_leaning_left: feedback.append("Torso: Lean forward to center")
            else: feedback.append("Torso: Lean back to center")
    else:
        feedback.append("Torso: Good")

    # --- 시각화 ---
    mp_drawing.draw_landmarks(annotated_image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    # ... (텍스트 표시 부분 변경 없음) ...
    for angle_name, angle_value in angles.items():
        if angle_name == 'torso': continue
        joint_name = angle_name.split('_')[1]; landmark_enum_name = f"{angle_name.split('_')[0].upper()}_{joint_name.upper()}"; landmark_idx = mp_pose.PoseLandmark[landmark_enum_name].value
        joint_coords_normalized = points[landmark_idx]; text_coords_pixels = tuple(np.multiply(joint_coords_normalized, [image.shape[1], image.shape[0]]).astype(int))
        text_offset_coords = (text_coords_pixels[0], text_coords_pixels[1] - 10); display_text = str(round(angle_value, 2))
        cv2.putText(annotated_image, display_text, text_offset_coords, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, display_text, text_offset_coords, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    
    shoulder_mid_pixels = tuple(np.multiply(shoulder_midpoint, [image.shape[1], image.shape[0]]).astype(int))
    hip_mid_pixels = tuple(np.multiply(hip_midpoint, [image.shape[1], image.shape[0]]).astype(int))
    cv2.line(annotated_image, shoulder_mid_pixels, hip_mid_pixels, (0, 255, 0), 2)

# --- 최종 결과물 생성 및 표시 ---
ui_panel_height = 150
h, w, _ = annotated_image.shape
final_image = np.full((h + ui_panel_height, w, 3), (50, 50, 50), dtype=np.uint8)
final_image[0:h, 0:w] = annotated_image
if not feedback:
    feedback.append("No pose detected")
for i, line in enumerate(feedback):
    text_y_position = h + 30 + i * 30
    cv2.putText(final_image, line, (10, text_y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

cv2.imshow('AI Pose Coach', final_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
pose.close()