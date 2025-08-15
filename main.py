import cv2
import mediapipe as mp
import numpy as np ### <-- 추가됨
import math ### <-- 추가됨

# --- 각도 계산 함수 --- ### <-- 추가됨
def calculate_angle(a,b,c):
    """세 점 a, b, c가 주어졌을 때, b 지점의 각도를 계산합니다."""
    # 각 점의 좌표를 numpy 배열로 변환
    a = np.array(a) # 첫 번째 점 (예: 어깨)
    b = np.array(b) # 두 번째 점 (예: 팔꿈치 - 각도를 계산할 지점)
    c = np.array(c) # 세 번째 점 (예: 손목)
    
    # 벡터 계산 (b->a 벡터, b->c 벡터)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    # 각도는 0도에서 180도 사이의 값으로 표시
    if angle > 180.0:
        angle = 360-angle
        
    return angle 

# 1. MediaPipe 설정 초기화
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=2,
    enable_segmentation=True,
    min_detection_confidence=0.5)

# 2. 이미지 불러오기 및 처리
IMAGE_FILE = 'test_pose.PNG'
image = cv2.imread(IMAGE_FILE)

if image is None:
    print(f"Error: '{IMAGE_FILE}' 파일을 찾을 수 없거나 열 수 없습니다.")
else:
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    # 3. 결과 그리기 및 각도 계산
    if results.pose_landmarks:
        annotated_image = image.copy()
        mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
            connection_drawing_spec=mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))
        
        # --- 각도 계산 로직 추가 --- ### <-- 추가됨
        try:
            # 랜드마크 좌표 목록을 가져옵니다.
            landmarks = results.pose_landmarks.landmark
            
            # 왼쪽 팔꿈치 각도 계산에 필요한 세 점의 좌표를 추출합니다.
            shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            
            # 각도를 계산합니다.
            angle = calculate_angle(shoulder, elbow, wrist)
            
            # 이미지에 각도를 텍스트로 표시합니다.
            # cv2.putText(이미지, 텍스트, 좌표, 폰트, 크기, 색상, 굵기)
            cv2.putText(annotated_image, str(round(angle, 2)), 
                           tuple(np.multiply(elbow, [image.shape[1], image.shape[0]]).astype(int)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        except:
            pass # 랜드마크가 감지되지 않으면 아무것도 하지 않고 넘어갑니다.
        
        # 4. 이미지 보여주기
        cv2.imshow('MediaPipe Pose 결과', annotated_image)
        cv2.waitKey(0)
    else:
        print("이미지에서 자세를 감지하지 못했습니다.")

cv2.destroyAllWindows()
pose.close()