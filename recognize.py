import cv2
import numpy as np
from insightface.app import FaceAnalysis

class FaceRecognizer:
    def __init__(self, features_db, det_thresh=0.3, min_face_size=50):  
        self.features_db = features_db
        self.app = FaceAnalysis(name='buffalo_l')
        self.app.prepare(ctx_id=0, det_size=(640, 480), det_thresh=det_thresh)
        self.threshold = 0.5  # 识别阈值
        self.det_thresh = det_thresh  # 检测阈值
        self.min_face_size = min_face_size  # 最小人脸尺寸（像素）

    def recognize_face(self, frame):
        """识别帧中的人脸"""
        # 检测所有人脸
        faces = self.app.get(frame)
        results = []
        
        for face in faces:
            bbox = face.bbox.astype(int)
            # 计算人脸尺寸
            face_width = bbox[2] - bbox[0]
            face_height = bbox[3] - bbox[1]
            face_size = min(face_width, face_height)
            
            # 只处理大于最小尺寸的人脸（近距离人脸）
            if face_size >= self.min_face_size:
                embedding = face.embedding
                name, score = self._match_face(embedding)
                results.append((bbox, name, score))
            
        return results

    def _match_face(self, embedding):
        """匹配人脸特征"""
        best_score = 0
        best_name = "Unknown"
        
        for name, features in self.features_db.items():
            for feat in features:
                # 计算余弦相似度
                score = np.dot(embedding, feat) / (np.linalg.norm(embedding) * np.linalg.norm(feat))
                if score > best_score and score > self.threshold:
                    best_score = score
                    best_name = name
                    
        return best_name, best_score

    def start_recognition(self):
        """启动实时人脸识别"""
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            results = self.recognize_face(frame)
            
            # 绘制识别结果
            for bbox, name, score in results:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{name} ({score:.2f})", 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            
            cv2.imshow('Face Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
