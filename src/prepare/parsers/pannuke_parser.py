import os
import cv2 as cv
import numpy as np
from typing import Iterator, List
from skimage import io
from .base import BaseParser, TileFeature

class PannukeParser(BaseParser):
    """
    针对 Pannuke 数据集的特异性解析器。能将图像及其多类别细胞掩码融合成一个TileFeature。
    """
    def __init__(self, data_root: str):
        super().__init__(data_root)
        self.dataset_name = "pannuke"

    def collect_all_image_ids(self) -> List[str]:
        """
        自动发现数据目录下所有配套的图像和掩码 ID。
        搜索 Images/*.png 并检查对应的 Masks/*.npy 是否存在。
        """
        img_dir = os.path.join(self.data_root, "Images")
        mask_dir = os.path.join(self.data_root, "Masks")
        
        if not os.path.exists(img_dir):
            print(f"[PannukeParser] 警告：图像目录不存在 {img_dir}")
            return []
            
        # 搜索所有 .png 结尾的文件作为潜在 ID
        all_ids = [f[:-4] for f in os.listdir(img_dir) if f.endswith(".png")]
        
        valid_ids = []
        for iid in all_ids:
            # 确认配套的掩码 npy 存在
            m_path = os.path.join(mask_dir, f"{iid}.npy")
            if os.path.exists(m_path):
                valid_ids.append(iid)
                
        print(f"[PannukeParser] 共发现 {len(valid_ids)} 个配套有效的图像数据对。")
        return sorted(valid_ids)

    def parse_image(self, image_id: str) -> Iterator[TileFeature]:
        img_path = os.path.join(self.data_root, "Images", f"{image_id}.png")
        mask_path = os.path.join(self.data_root, "Masks", f"{image_id}.npy")
        
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            print(f"[PannukeParser] 跳过 {image_id}，未找到对应图或掩码。")
            return

        print(f"[PannukeParser] 正在解析图像和掩码: {image_id}")
        image_array = io.imread(img_path) # (256, 256, 3)
        anno = np.load(mask_path, allow_pickle=True)[()]
        
        inst_map = anno['inst_map']
        type_map = anno['type_map']
        
        cell_ids = []
        xs = []
        ys = []
        gt_labels = []

        # 根据潘多克预处理逻辑获取细胞质心位置
        num_classes = 5
        pid_list = np.unique(inst_map)[1:] # 忽略背景 0
        for pid in pid_list:
            src = ((inst_map == pid) * 255).astype(np.uint8)
            contours = cv.findContours(src, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
            if not contours:
                continue
            cnt = max(contours, key=cv.contourArea)
            
            M = cv.moments(cnt)
            if M['m00']:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                dist = cv.distanceTransform(src, cv.DIST_L1, 3)
                if dist.max() == 0:
                    cx, cy = np.argwhere(src > 0)[0, [1, 0]].tolist()
                else:
                    cx, cy = np.argwhere(dist == dist.max())[0, [1, 0]].tolist()
            
            # 使用质心位置对应的 type_map 获取 GT 标签
            cls = type_map[cy, cx]
            if cls > 0:
                cell_ids.append(int(pid))
                xs.append(cx)
                ys.append(cy)
                gt_labels.append(int(cls - 1)) # PanNuke原始类别从1-5，转化为0-4

        if not cell_ids:
            return

        yield TileFeature(
            dataset_name=self.dataset_name,
            image_id=image_id,
            image_array=image_array,
            inst_map=inst_map,
            type_map=type_map,
            cell_ids=cell_ids,
            xs=xs,
            ys=ys,
            gt_labels=gt_labels
        )
