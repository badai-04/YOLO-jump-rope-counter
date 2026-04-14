"""
主程序入口
"""
import cv2
import yaml
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List

from src.model import YOLOPoseDetector
from src.motion_analyzer import MultiPersonMotionAnalyzer, MotionState
from src.feature_builder import MultiPersonFeatureBuilder
from src.counter import MultiPersonCounter
from src.utils import print_device_info


class JumpRopeCountingSystem:
    """跳绳计数系统主类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化系统
        """
        # 显示GPU信息
        print_device_info()
        
        # 加载配置
        self.config = self._load_config(config_path)
        
        # 初始化各模块
        model_config = self.config['model']
        self.detector = YOLOPoseDetector(
            model_path=model_config['model_path'],
            conf_threshold=model_config['conf_threshold'],
            iou_threshold=model_config['iou_threshold'],
            device=model_config['device']
        )
        
        self.motion_analyzer = MultiPersonMotionAnalyzer(
            self.config['motion_states']
        )
        
        self.feature_builder = MultiPersonFeatureBuilder(
            self.config['feature_vector']
        )
        
        self.counter = MultiPersonCounter(
            self.config['counting']
        )
        
        # 人员跟踪
        self.person_positions = {}
        self.person_id_counter = 0
        self.tracking_threshold = self.config['multi_person'].get('min_distance', 100)
        
        # 为每个人维护运动状态序列
        self.person_motion_states = {}  
        
        # 人员出现帧数计数
        self.person_frame_count = {} 
        
        # 可视化配置
        self.vis_config = self.config['visualization']
        
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def _assign_person_id(self, bbox: List[float], keypoints: np.ndarray) -> str:
        """
        为检测到的人员分配ID
        """
        # 左髋和右髋的索引
        left_hip_idx = 11
        right_hip_idx = 12
        
        # 检查髋部关键点是否可见
        left_hip = keypoints[left_hip_idx]
        right_hip = keypoints[right_hip_idx]
        
        if left_hip[2] > 0 and right_hip[2] > 0:
            # 两个髋部都可见，使用平均值
            center = np.array([(left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2])
        elif left_hip[2] > 0:
            # 只有左髋可见
            center = left_hip[:2]
        elif right_hip[2] > 0:
            # 只有右髋可见
            center = right_hip[:2]
        else:
            # 髋部都不可见，使用边界框中心点
            x1, y1, x2, y2 = bbox
            center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        
        # 查找最近的人员
        closest_id = None
        min_distance = self.tracking_threshold
        
        for person_id, position in self.person_positions.items():
            distance = np.linalg.norm(center - position)
            if distance < min_distance:
                min_distance = distance
                closest_id = person_id
        
        # 如果找到最近的人员，更新位置
        if closest_id is not None:
            self.person_positions[closest_id] = center
            return closest_id
        
        # 否则创建新的人员ID
        person_id = f"person_{self.person_id_counter}"
        self.person_positions[person_id] = center
        self.person_id_counter += 1
        return person_id
    
    def process_frame(self, frame: np.ndarray, frame_id: int = 0) -> np.ndarray:
        """
        处理单帧图像
        frame: 输入图像
        frame_id: 帧ID
        """
        # 1. 人体姿态检测
        detections = self.detector.detect(frame)
        
        # 2. 为每个检测到的人员处理
        for detection in detections:
            keypoints = np.array(detection['keypoints'])
            bbox = detection['bbox']
            
            # 分配人员ID
            person_id = self._assign_person_id(bbox, keypoints)
            
            # 新人员需要验证出现帧数
            if person_id not in self.person_frame_count:
                self.person_frame_count[person_id] = 0
            self.person_frame_count[person_id] += 1
            
            # 少于5帧的短暂出现不处理
            if self.person_frame_count[person_id] < 5:
                continue
            
            # 3. 分析运动状态
            motion_state = self.motion_analyzer.analyze(person_id, keypoints)
            
            # 4. 维护运动状态序列
            if person_id not in self.person_motion_states:
                self.person_motion_states[person_id] = []
            self.person_motion_states[person_id].append(motion_state)
            
            # 限制序列长度
            if len(self.person_motion_states[person_id]) > 60:
                self.person_motion_states[person_id].pop(0)
            
            # 5. 构建特征向量
            state_sequence = self.person_motion_states[person_id]
            feature_vector = self.feature_builder.build_simple_feature_vector(state_sequence)
            
            # 6. 计数
            self.counter.count_jump(person_id, feature_vector, motion_state.value)
        
        # 6. 可视化
        if self.vis_config['enable']:
            vis_frame = self._visualize(frame, detections)
            return vis_frame
        
        return frame
    
    def _visualize(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        可视化结果
        frame: 原始图像
        detections: 检测结果
        """
        vis_frame = frame.copy()
        
        # 获取所有人员的计数
        counts = self.counter.get_all_counts()
        
        # 绘制检测结果
        for i, detection in enumerate(detections):
            bbox = detection['bbox']
            keypoints = np.array(detection['keypoints'])
            
            # 获取对应的人员ID和计数
           # 修正可视化代码
            person_id = self._assign_person_id(bbox, keypoints)  # 使用真实ID
            count = counts.get(person_id, 0)
            
            # 绘制边界框
            if self.vis_config['show_bbox']:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制关键点
            if self.vis_config['show_keypoints']:
                for kpt in keypoints:
                    if kpt[2] > 0:  # 可见
                        x, y = int(kpt[0]), int(kpt[1])
                        cv2.circle(vis_frame, (x, y), 3, (0, 255, 255), -1)
            
            # 绘制骨架
            if self.vis_config['show_skeleton']:
                skeleton = [
                    [0, 1], [0, 2], [1, 3], [2, 4],
                    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
                    [5, 11], [6, 12], [11, 12],
                    [11, 13], [13, 15], [12, 14], [14, 16]
                ]
                for connection in skeleton:
                    pt1_idx, pt2_idx = connection
                    pt1 = keypoints[pt1_idx]
                    pt2 = keypoints[pt2_idx]
                    if pt1[2] > 0 and pt2[2] > 0:
                        x1_pt, y1_pt = int(pt1[0]), int(pt1[1])
                        x2_pt, y2_pt = int(pt2[0]), int(pt2[1])
                        cv2.line(vis_frame, (x1_pt, y1_pt), (x2_pt, y2_pt), (255, 0, 0), 2)
            
            # 显示计数
            if self.vis_config['show_count']:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.putText(vis_frame, f"Count: {count}", 
                           (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.7, (0, 255, 255), 2)
                
        return vis_frame
    
    def process_video(self, video_path: str, output_path: str = None):
        """
        处理视频文件
        video_path: 输入视频路径
        output_path: 输出视频路径
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return
        
        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 设置运动分析器的帧率
        self.motion_analyzer.set_fps(fps)
        
        # 创建视频写入器
        writer = None
        if output_path and self.config['output']['save_video']:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        print(f"开始处理视频: {video_path}")
        print(f"分辨率: {width}x{height}, FPS: {fps}")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 处理帧
                processed_frame = self.process_frame(frame, frame_count)
                
                # 保存帧
                if writer is not None:
                    writer.write(processed_frame)
                
                # 显示结果
                if self.vis_config['enable']:
                    cv2.imshow('Jump Rope Counting', processed_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                frame_count += 1
                
                # 每100帧打印一次进度
                if frame_count % 100 == 0:
                    print(f"已处理 {frame_count} 帧")
        
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            
            # 打印最终计数
            counts = self.counter.get_all_counts()
            print("\n===== 最终计数 =====")
            for person_id, count in counts.items():
                print(f"{person_id}: {count} 次")
            print(f"总共处理了 {frame_count} 帧")
    
    def process_camera(self, camera_id: int = 0):
        """
        处理摄像头输入
        
        Args:
            camera_id: 摄像头ID
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"无法打开摄像头: {camera_id}")
            return
        
        # 获取摄像头属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30  # 默认值
        
        self.motion_analyzer.set_fps(fps)
        
        print(f"开始处理摄像头输入 (FPS: {fps})")
        print("按 'q' 键退出")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 处理帧
                processed_frame = self.process_frame(frame)
                
                # 显示结果
                cv2.imshow('Jump Rope Counting', processed_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            # 打印最终计数
            counts = self.counter.get_all_counts()
            print("\n===== 最终计数 =====")
            for person_id, count in counts.items():
                print(f"{person_id}: {count} 次")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='基于YOLOPose的跳绳计数系统')
    parser.add_argument('--video', type=str, help='输入视频文件路径')
    parser.add_argument('--camera', type=int, default=None, help='摄像头ID（数字）')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--output', type=str, help='输出视频路径')
    
    args = parser.parse_args()
    
    # 创建系统实例
    system = JumpRopeCountingSystem(config_path=args.config)
    
    # 处理输入
    if args.video:
        system.process_video(args.video, args.output)
    elif args.camera is not None:
        system.process_camera(args.camera)
    else:
        # 默认使用摄像头0
        print("未指定输入源，使用默认摄像头...")
        system.process_camera(0)


if __name__ == '__main__':
    main()

