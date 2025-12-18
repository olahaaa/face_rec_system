import pickle
from dataset import FaceDataset
from face_recognise import FaceRecognizer

def main():
    # 初始化人脸数据集
    dataset = FaceDataset()
    
    # 菜单选择
    while True:
        print("\n人脸识别系统")
        print("1. 采集人脸数据")
        print("2. 进行人脸识别")
        print("3. 退出")
        
        choice = input("请选择操作: ")
        
        if choice == '1':
            name = input("请输入要采集的人名: ")
            num = int(input("请输入采集样本数量(默认20): ") or "20")
            dataset.collect_face(name, num)
            
            # 保存特征库
            features = dataset.build_features()
            with open('face_features.pkl', 'wb') as f:
                pickle.dump(features, f)
            print("人脸特征库已更新")

            # 保存特征库后添加
            with open('face_features.pkl', 'rb') as f:
                check_features = pickle.load(f)
            print(f"保存的特征库内容: {len(check_features)} 个人脸数据")

            
        elif choice == '2':
            try:
                # 加载特征库
                with open('face_features.pkl', 'rb') as f:
                    features = pickle.load(f)
                
                if not features:
                    print("特征库为空，请先采集人脸数据")
                    continue
                    
                # 启动识别
                recognizer = FaceRecognizer(features)
                print("开始人脸识别，按q退出")
                recognizer.start_recognition()
                
            except FileNotFoundError:
                print("未找到特征库，请先采集人脸数据")
                
        elif choice == '3':
            print("退出系统")
            break
            
        else:
            print("无效的选择，请重试")

if __name__ == "__main__":
    main()
