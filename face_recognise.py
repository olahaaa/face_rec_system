import cv2
import numpy as np
from insightface.app import FaceAnalysis

class FaceRecognizer:
    def __init__(self, features_db):
        self.features_db = features_db
        self.app = FaceAnalysis(name='buffalo_l')
        self.app.prepare(ctx_id=0, det_size=(640, 480))
        self.threshold = 0.4  # 识别阈值

    def recognize_face(self, frame, noses: list):
        """识别帧中的人脸"""
        faces = self.app.get(frame)
        results = []
        
        
        for face in faces:
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            corner1 = [x1, y1]
            corner2 = [x2, y2]
            
            for nose in noses:
                if isPointInRectangle(corner1, corner2, nose):
                    embedding = face.embedding
                    name, score = self._match_face(embedding)
                    results.append(name)
            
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
        cap = cv2.VideoCapture(4)
        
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
        
        
        
def isPointInRectangle(rect_corner1, rect_corner2, point, epsilon=1e-10):
    """
    判断浮点数坐标点是否在矩形内（考虑浮点精度）
    
    参数:
        rect_corner1: 矩形对角顶点1 (x1, y1)
        rect_corner2: 矩形对角顶点2 (x2, y2)
        point: 要判断的点 (x, y)
        epsilon: 浮点比较容差(默认1e-10)
    
    返回:
        bool: True如果在矩形内或边界上，False否则
    """
    # 确定矩形的边界（考虑浮点数）
    # print(rect_corner1, rect_corner2)
    left = min(rect_corner1[0], rect_corner2[0])
    right = max(rect_corner1[0], rect_corner2[0])
    bottom = min(rect_corner1[1], rect_corner2[1])
    top = max(rect_corner1[1], rect_corner2[1])
    
    # 检查点是否在矩形内（考虑浮点误差）
    x_inside = (point[0] >= left - epsilon) and (point[0] <= right + epsilon)
    y_inside = (point[1] >= bottom - epsilon) and (point[1] <= top + epsilon)
    
    return x_inside and y_inside
   