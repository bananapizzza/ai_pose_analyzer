import numpy as np
from mediapipe.python.solutions import pose as mp_pose

def calculate_angle(a,b,c):
    """Calculates the angle at point b, given three points a, b, and c."""
    a = np.array(a) # First
    b = np.array(b) # Mid
    c = np.array(c) # End
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
        
    return angle 

def analyze_warrior2(points, rules):
    """Analyzes the Warrior II pose, calculates angles, and generates feedback."""
    angles = {}
    feedback = []

    # --- 1. Calculate all necessary angles ---
    angles['left_elbow'] = calculate_angle(points[mp_pose.PoseLandmark.LEFT_SHOULDER.value], points[mp_pose.PoseLandmark.LEFT_ELBOW.value], points[mp_pose.PoseLandmark.LEFT_WRIST.value])
    angles['right_elbow'] = calculate_angle(points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value], points[mp_pose.PoseLandmark.RIGHT_ELBOW.value], points[mp_pose.PoseLandmark.RIGHT_WRIST.value])
    angles['left_knee'] = calculate_angle(points[mp_pose.PoseLandmark.LEFT_HIP.value], points[mp_pose.PoseLandmark.LEFT_KNEE.value], points[mp_pose.PoseLandmark.LEFT_ANKLE.value])
    angles['right_knee'] = calculate_angle(points[mp_pose.PoseLandmark.RIGHT_HIP.value], points[mp_pose.PoseLandmark.RIGHT_KNEE.value], points[mp_pose.PoseLandmark.RIGHT_ANKLE.value])
    
    # Anatomical shoulder angles
    left_shoulder = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    left_elbow = points[mp_pose.PoseLandmark.LEFT_ELBOW.value]
    left_shoulder_vertical = [left_shoulder[0], left_shoulder[1] + 0.1]
    angles['left_shoulder'] = calculate_angle(left_shoulder_vertical, left_shoulder, left_elbow)
    
    right_shoulder = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    right_elbow = points[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
    right_shoulder_vertical = [right_shoulder[0], right_shoulder[1] + 0.1]
    angles['right_shoulder'] = calculate_angle(right_shoulder_vertical, right_shoulder, right_elbow)

    # --- 2. Evaluate the pose based on rules ---
    
    # Knee evaluation
    if angles['left_knee'] < angles['right_knee']: 
        front_knee_angle = angles['left_knee']
        back_knee_angle = angles['right_knee']
    else: 
        front_knee_angle = angles['right_knee']
        back_knee_angle = angles['left_knee']
    
    if front_knee_angle > rules['front_knee']['max']: feedback.append("Front knee: Bend more")
    elif front_knee_angle < rules['front_knee']['min']: feedback.append("Front knee: Over-bent")
    else: feedback.append("Front knee: Good")
    
    if back_knee_angle < rules['back_knee']['min']: feedback.append("Back knee: Straighten more")
    else: feedback.append("Back knee: Good")
    
    # Shoulder evaluation
    if angles['left_shoulder'] < rules['shoulders']['min'] or angles['right_shoulder'] < rules['shoulders']['min']:
        feedback.append("Shoulders: Raise arms higher")
    elif angles['left_shoulder'] > rules['shoulders']['max'] or angles['right_shoulder'] > rules['shoulders']['max']:
        feedback.append("Shoulders: Lower arms slightly")
    else:
        feedback.append("Shoulders: Good")

    # Torso evaluation
    nose = points[mp_pose.PoseLandmark.NOSE.value]
    left_shoulder_coords = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder_coords = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    shoulder_midpoint = [(left_shoulder_coords[0] + right_shoulder_coords[0]) / 2, (left_shoulder_coords[1] + right_shoulder_coords[1]) / 2]
    
    pose_orientation = 'left' if nose[0] < shoulder_midpoint[0] else 'right'
    
    hip_midpoint = [(points[mp_pose.PoseLandmark.LEFT_HIP.value][0] + points[mp_pose.PoseLandmark.RIGHT_HIP.value][0]) / 2, (points[mp_pose.PoseLandmark.LEFT_HIP.value][1] + points[mp_pose.PoseLandmark.RIGHT_HIP.value][1]) / 2]
    torso_vertical_point = [shoulder_midpoint[0], shoulder_midpoint[1] - 1]
    torso_angle = calculate_angle(hip_midpoint, shoulder_midpoint, torso_vertical_point)

    if torso_angle > rules['torso']['max']:
        is_leaning_left = hip_midpoint[0] > shoulder_midpoint[0]
        if pose_orientation == 'left':
            if is_leaning_left: feedback.append("Torso: Lean back to center")
            else: feedback.append("Torso: Lean forward to center")
        else: # Facing right
            if is_leaning_left: feedback.append("Torso: Lean forward to center")
            else: feedback.append("Torso: Lean back to center")
    else:
        feedback.append("Torso: Good")

    return angles, feedback