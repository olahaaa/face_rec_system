import cv2
from ultralytics import YOLO
import pickle
from collections import deque
import numpy as np
import time
from face_recognise import FaceRecognizer


# 加载预训练的 YOLOv11-Pose 模型（假设模型名称为 'yolov11-pose.pt'）
person_yolo_model = YOLO('yolo11s-pose.pt')  # 替换为实际模型路径

with open('face_features.pkl', 'rb') as f:
    features = pickle.load(f)
if not features:
    print("特征库为空，请先采集人脸数据")

recognizer = FaceRecognizer(features)

def getNoseInVenue(frame) -> list:
    '''
    获取在场内的人的鼻子的坐标
    '''
    global person_yolo_model
    results = person_yolo_model(frame, stream=True, verbose=False)
    
    for result in results:
        keypoints = result.keypoints.xy.cpu().numpy()  
        boxes = result.boxes.xyxy.cpu().numpy()
        
        mask = boxes[:,3] > 350
        filtered_keypoints = keypoints[mask]
        nose_points = filtered_keypoints[:, 0, :]  # 形状: [N, 2], N=人数
        nose_points =list(nose_points)
        
        return nose_points
   


# 打开摄像头（或视频文件）
cap = cv2.VideoCapture(6)  # 0 表示默认摄像头，也可替换为视频路径

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow('test', frame)
    if cv2.waitKey(1) == ord('q'):
        break
    
    
    noses = getNoseInVenue(frame)
    face_results = recognizer.recognize_face(frame, noses)
    print(f'识别到有{face_results}')
    
    
    # time.sleep()
    
    
