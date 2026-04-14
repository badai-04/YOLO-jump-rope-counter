"""
YOLOPose模型封装模块
"""
import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from ultralytics import YOLO


class YOLOPoseDetector:
    """YOLOPose姿态检测器"""
    
    def __init__(self, model_path: str = "yolov8m-pose.pt", 
                 conf_threshold: float = 0.25,
                 iou_threshold: float = 0.45,
                 device: str = "cuda"):
        """
        初始化YOLOPose检测器
        
        Args:
            model_path: 模型文件路径
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            device: 设备类型 (cuda/cpu)
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        
        # 加载模型
        print(f"正在加载YOLOPose模型: {model_path}")
        
        # 检查CUDA可用性
        if torch.cuda.is_available() and device == "cuda":
            print(f"检测到 {torch.cuda.get_device_name(0)} GPU")
            print(f"CUDA版本: {torch.version.cuda}")
        else:
            if device == "cuda":
                print("警告: 请求使用CUDA但GPU不可用，将使用CPU")
            else:
                print("使用CPU模式")
        
        # 加载模型并移动到指定设备
        self.model = YOLO(model_path)
        self.model.to(self.device)
        
        print(f"✓ 模型已成功加载到设备: {self.device}")
        if self.device.startswith('cuda'):
            print(f"  显存使用: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        
        # COCO 17关键点定义
        self.keypoint_names = [
            "nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle"
        ]
        
        # 腿部关键点索引
        self.leg_keypoint_indices = [13, 14, 15, 16]  # 左膝、右膝、左踝、右踝
        
        # 骨架连接定义
        self.skeleton = [
            [0, 1], [0, 2], [1, 3], [2, 4],  # 头部
            [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],  # 手臂
            [5, 11], [6, 12],  # 肩膀到髋部
            [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]  # 躯干和腿部
        ]
    
    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        检测单帧图像中的人体姿态
        
        Args:
            frame: 输入图像，numpy数组，BGR格式
        
        Returns:
            检测结果列表，每个元素包含:
            - bbox: 边界框 [x1, y1, x2, y2]
            - keypoints: 关键点数组，shape: (17, 3) [x, y, confidence]
            - confidence: 检测置信度
        """
        # YOLOPose推理
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,  # 显式指定设备
            verbose=False
        )
        
        detections = []
        
        if len(results) > 0 and results[0].keypoints is not None:
            keypoints_data = results[0].keypoints.data.cpu().numpy()  # shape: (N, 17, 3)
            boxes = results[0].boxes.xyxy.cpu().numpy()  # shape: (N, 4)
            confidences = results[0].boxes.conf.cpu().numpy()  # shape: (N,)
            
            for i in range(len(keypoints_data)):
                detection = {
                    'bbox': boxes[i].tolist(),
                    'keypoints': keypoints_data[i].tolist(),
                    'confidence': float(confidences[i])
                }
                detections.append(detection)
        
        return detections
    
    def get_leg_keypoints(self, detection: dict) -> np.ndarray:
        """
        提取腿部关键点
        
        Args:
            detection: 检测结果
        
        Returns:
            腿部关键点数组，shape: (4, 3) [x, y, confidence]
        """
        keypoints = np.array(detection['keypoints'])
        leg_kpts = keypoints[self.leg_keypoint_indices]
        return leg_kpts
    
    def visualize_keypoints(self, frame: np.ndarray, detections: List[dict]) -> np.ndarray:
        """
        在图像上可视化关键点和骨架
        
        Args:
            frame: 输入图像
            detections: 检测结果列表
        
        Returns:
            可视化后的图像
        """
        import cv2
        
        vis_frame = frame.copy()
        
        for detection in detections:
            keypoints = np.array(detection['keypoints'])
            bbox = detection['bbox']
            
            # 绘制边界框
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制骨架
            for connection in self.skeleton:
                pt1_idx, pt2_idx = connection
                pt1 = keypoints[pt1_idx]
                pt2 = keypoints[pt2_idx]
                
                # 检查可见性
                if pt1[2] > 0 and pt2[2] > 0:  # confidence > 0
                    x1_pt, y1_pt = int(pt1[0]), int(pt1[1])
                    x2_pt, y2_pt = int(pt2[0]), int(pt2[1])
                    cv2.line(vis_frame, (x1_pt, y1_pt), (x2_pt, y2_pt), (255, 0, 0), 2)
            
            # 绘制关键点
            for i, kpt in enumerate(keypoints):
                if kpt[2] > 0:  # confidence > 0
                    x, y = int(kpt[0]), int(kpt[1])
                    
                    # 腿部关键点用特殊颜色标记
                    if i in self.leg_keypoint_indices:
                        cv2.circle(vis_frame, (x, y), 5, (0, 0, 255), -1)
                    else:
                        cv2.circle(vis_frame, (x, y), 3, (0, 255, 255), -1)
        
        return vis_frame
    
    def __del__(self):
        """清理资源"""
        if hasattr(self, 'model'):
            del self.model

