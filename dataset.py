import os
import cv2
from insightface.app import FaceAnalysis

class FaceDataset:
    def __init__(self, det_thresh=0.3, min_face_size=50):
        # 初始化人脸图像保存目录
        self.data_dir = "./face_data"
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        # 初始化insightface模型
        self.model = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.model.prepare(ctx_id=0, det_size=(640, 640), det_thresh=det_thresh)
        self.det_thresh = det_thresh  # 检测阈值
        self.min_face_size = min_face_size  # 最小人脸尺寸（像素）

    def collect_face(self, name, sample_num=20):
        """自动采集人脸数据，检测到人脸时自动保存，无需手动按键"""
        person_dir = os.path.join(self.data_dir, name)
        if not os.path.exists(person_dir):
            os.makedirs(person_dir)
        
        cap = cv2.VideoCapture(0)
        count = 0
        # 用于避免连续保存同一帧（添加微小延迟）
        frame_skip = 5  # 每5帧检查一次人脸
        frame_count = 0
        
        print(f"开始自动采集 {name} 的人脸，共需 {sample_num} 张，按 'q' 可提前退出")
        
        while cap.isOpened() and count < sample_num:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            # 每隔frame_skip帧处理一次，避免重复保存
            if frame_count % frame_skip != 0:
                continue
            
            # 检测人脸
            faces = self.model.get(frame)
            for face in faces:
                bbox = face.bbox.astype(int)
                # 计算人脸尺寸
                face_width = bbox[2] - bbox[0]
                face_height = bbox[3] - bbox[1]
                face_size = min(face_width, face_height)
                
                # 只显示大于最小尺寸的人脸（近距离人脸）
                if face_size >= self.min_face_size:
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # 显示采集进度
            cv2.putText(frame, f"Collected: {count}/{sample_num}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Auto Collecting Face (q: quit)", frame)
            
            # 检测到符合尺寸要求的人脸且未达到采集数量时自动保存
            valid_faces = [face for face in faces if min(face.bbox[2] - face.bbox[0], face.bbox[3] - face.bbox[1]) >= self.min_face_size]
            if valid_faces and count < sample_num:
                # 可以选择保存裁剪后的人脸区域，这里保存整帧
                img_path = os.path.join(person_dir, f"{count+1}.jpg")
                cv2.imwrite(img_path, frame)
                count += 1
                print(f"已自动保存 {count}/{sample_num} 张")
            
            # 按q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"{name} 的人脸采集完成，共保存 {count} 张图像")

    def build_features(self):
        features = {}
        print(f"开始遍历特征目录: {self.data_dir}")
        
        for name in os.listdir(self.data_dir):
            person_dir = os.path.join(self.data_dir, name)
            if not os.path.isdir(person_dir):
                continue
            
            features[name] = []
            for img_name in os.listdir(person_dir):
                if not img_name.endswith(('.jpg', '.png')):
                    continue
                
                img_path = os.path.join(person_dir, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                faces = self.model.get(img)
                if faces:
                    # 只使用符合尺寸要求的人脸
                    valid_faces = [face for face in faces if min(face.bbox[2] - face.bbox[0], face.bbox[3] - face.bbox[1]) >= self.min_face_size]
                    if valid_faces:
                        feat = valid_faces[0].embedding
                        features[name].append(feat)
        
        # 过滤无有效特征的条目
        features = {k: v for k, v in features.items() if v}
        print(f"特征库构建完成，共 {len(features)} 个人物")
        return features
