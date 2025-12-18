import cv2
from insightface.app import FaceAnalysis
"""
使用insightface检测人脸，并根据设置的最小人脸尺寸过滤人脸
若选择过滤，则小于最小尺寸的人脸不会被框出
若选择不过滤，则会框出所有的人脸
"""

class Checksize:
    def __init__(self, det_thresh=0.3, min_face_size=0):
        self.det_thresh = det_thresh
        self.min_face_size = min_face_size
        # 初始化独立的人脸检测模型
        self.app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=self.det_thresh)

    def check(self, camera_index=0, check_flag=False):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("无法打开摄像头")
            return

        print("按 q 退出")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = self.app.get(frame)
            for face in faces:
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox
                face_width = x2 - x1
                face_height = y2 - y1
                min_side = min(face_width, face_height)

                # 若需要基于阈值筛选，可启用以下判断
                if min_side < self.min_face_size and check_flag == True:
                    continue

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"min_side: {min_side}px",
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Face Detection (min side annotated)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


def checksize(min_size, check_flag):
    checker = Checksize(det_thresh=0.3, min_face_size=min_size)
    checker.check(camera_index=0, check_flag=check_flag)


if __name__ == "__main__":
    check_flag = input("是否过滤(1过滤, !1不过滤): ")
    if check_flag == "1":
        check_flag = True
        min_size = input("请输入过滤尺寸: ")
    else:
        check_flag = False
        min_size = 0
    checksize(int(min_size), bool(check_flag))


