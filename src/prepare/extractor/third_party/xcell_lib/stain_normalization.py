import os
import cv2
import numpy as np
from PIL import Image
from loguru import logger

# Reinhard Normalization Implementation
class ReinhardNormalizer:
    def __init__(self):
        self.target_means = None
        self.target_stds = None

    def fit(self, target_image):
        """
        Compute means and stds from the target image (reference).
        target_image: RGB image float32 [0, 1]
        """
        lab = cv2.cvtColor(target_image, cv2.COLOR_RGB2LAB)
        self.target_means = [np.mean(lab[..., i]) for i in range(3)]
        self.target_stds = [np.std(lab[..., i]) for i in range(3)]

    def transform(self, source_image):
        """
        Normalize source image to match target statistics.
        source_image: RGB image float32 [0, 1]
        Returns: Normalized RGB image float32 [0, 1]
        """
        lab = cv2.cvtColor(source_image, cv2.COLOR_RGB2LAB)
        means = [np.mean(lab[..., i]) for i in range(3)]
        stds = [np.std(lab[..., i]) for i in range(3)]

        # Normalize
        norm_lab = lab.copy()
        for i in range(3):
            if stds[i] == 0:
                continue
            norm_lab[..., i] = ((lab[..., i] - means[i]) / stds[i]) * self.target_stds[i] + self.target_means[i]

        # Clip values
        norm_lab[..., 0] = np.clip(norm_lab[..., 0], 0, 100)
        norm_lab[..., 1] = np.clip(norm_lab[..., 1], -128, 127)
        norm_lab[..., 2] = np.clip(norm_lab[..., 2], -128, 127)

        return cv2.cvtColor(norm_lab, cv2.COLOR_LAB2RGB)

def get_reference_path(source):
    # 获取当前文件所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    ref_dir = os.path.join(current_dir, 'stain_reference')
    
    source_path = os.path.join(ref_dir, '1_2196.png')
    if source == "Adrenal_gland":
        source_path = os.path.join(ref_dir, '3_1449.png')
    elif source == "Bile_duct":
        source_path = os.path.join(ref_dir, '1_1464.png')
    elif source == "Bladder":
        source_path = os.path.join(ref_dir, '1_1670.png')
    elif source == "Breast":
        source_path = os.path.join(ref_dir, '3_582.png')
    elif source == "Cervix":
        source_path = os.path.join(ref_dir, '1_1784.png')
    elif source == "Colon":
        source_path = os.path.join(ref_dir, '3_2682.png')
    elif source == "Esophagus":
        source_path = os.path.join(ref_dir, '1_1236.png')
    elif source == "HeadNeck":
        source_path = os.path.join(ref_dir, '3_2055.png')
    elif source == "Kidney":
        source_path = os.path.join(ref_dir, '3_2144.png')
    elif source == "Liver":
        source_path = os.path.join(ref_dir, '1_2196.png')
    elif source == "Lung":
        source_path = os.path.join(ref_dir, '2_913.png')
    elif source == "Ovarian":
        source_path = os.path.join(ref_dir, '3_2305.png')
    elif source == "Pancreatic":
        source_path = os.path.join(ref_dir, '1_1286.png')
    elif source == "Prostate":
        source_path = os.path.join(ref_dir, '3_2360.png')
    elif source == "Skin":
        source_path = os.path.join(ref_dir, '3_2408.png')
    elif source == "Stomach":
        source_path = os.path.join(ref_dir, '1_2500.png')
    elif source == "Testis":
        source_path = os.path.join(ref_dir, '2_1251.png')
    elif source == "Thyroid":
        source_path = os.path.join(ref_dir, '1_1099.png')
    elif source == "Uterus":
        source_path = os.path.join(ref_dir, '3_2581.png')
    
    return source_path

def initialize_normalizer(source_type="Lung"):
    """
    Initialize and return a ReinhardNormalizer fitted with the reference image for the given source type.
    """
    logger.info(f'[StainNorm] 开始初始化归一化器: source_type={source_type}')
    
    source_path = get_reference_path(source_type)
    logger.debug(f'[StainNorm] 参考图像路径: {source_path}')
    
    if not os.path.exists(source_path):
        logger.warning(f'[StainNorm] 参考图像不存在: {source_path}')
        # Fallback to default if specific not found
        default_path = get_reference_path("Lung") # Use Lung as default fallback
        if os.path.exists(default_path):
            source_path = default_path
            logger.info(f'[StainNorm] 使用默认参考图像: {default_path}')
        else:
            logger.error(f'[StainNorm] 默认参考图像也不存在: {default_path}')
            return None
    
    if os.path.exists(source_path):
        try:
            logger.debug(f'[StainNorm] 加载参考图像: {source_path}')
            source_image = Image.open(source_path).convert('RGB')
            source_np = np.array(source_image).astype(np.float32) / 255.0
            
            logger.debug(f'[StainNorm] 创建 ReinhardNormalizer 实例')
            reinhard_normalizer = ReinhardNormalizer()
            
            logger.debug(f'[StainNorm] 拟合参考图像')
            reinhard_normalizer.fit(source_np)
            
            logger.info(f'[StainNorm] 归一化器初始化成功: source_type={source_type}')
            return reinhard_normalizer
        except Exception as e:
            logger.error(f'[StainNorm] 初始化失败: {e}')
            return None
    else:
        logger.error(f'[StainNorm] 参考图像路径不存在: {source_path}')
        return None

def normalize_tile(tile_np, normalizer, white_threshold=230):
    """
    Normalize a single tile (numpy array) using the provided normalizer.
    
    Args:
        tile_np: Numpy array (H, W, 3) uint8 or float
        normalizer: Fitted ReinhardNormalizer instance
        white_threshold: Threshold for keeping white background (0-255)
    
    Returns:
        Normalized tile (H, W, 3) uint8
    """
    if normalizer is None:
        return tile_np.astype(np.uint8)

    # Ensure float32 [0, 1]
    if tile_np.dtype == np.uint8:
        original_float = tile_np.astype(np.float32) / 255.0
    else:
        original_float = tile_np

    # Normalize
    try:
        norm_img = normalizer.transform(original_float)
        # Clip to 0-1 range for float conversion back to uint8
        norm_img = np.clip(norm_img, 0, 1)
        norm_uint8 = (norm_img * 255).astype(np.uint8)
        
        # Keep white background
        original_uint8 = (original_float * 255).astype(np.uint8)
        white_mask = np.all(original_uint8 > white_threshold, axis=2)
        
        result_img = norm_uint8.copy()
        result_img[white_mask] = original_uint8[white_mask]
        
        return result_img
    except Exception as e:
        print(f"Normalization error: {e}")
        return (original_float * 255).astype(np.uint8)

def batch_color_normalize_with_white_mask(source, input_folder, output_folder, white_threshold=230):
    """
    批量对文件夹中的PNG图像进行染色标准化处理 (兼容旧接口)
    """
    os.makedirs(output_folder, exist_ok=True)
    reinhard_normalizer = initialize_normalizer(source)
    
    if reinhard_normalizer is None:
        print("Error: Could not initialize normalizer.")
        return

    # 获取输入文件夹中所有PNG文件
    png_files = []
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.lower().endswith('.png'):
                png_files.append(os.path.join(root, file))
    
    print(f"找到 {len(png_files)} 个PNG图像文件")
    
    processed_count = 0
    for i, target_path in enumerate(png_files, 1):
        try:
            original_image = Image.open(target_path).convert('RGB')
            original_np = np.array(original_image)
            
            result_img = normalize_tile(original_np, reinhard_normalizer, white_threshold)
            
            relative_path = os.path.relpath(target_path, input_folder)
            output_path = os.path.join(output_folder, relative_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            Image.fromarray(result_img).save(output_path)
            processed_count += 1
            
        except Exception as e:
            print(f"  错误: 处理 {target_path} 时出错 - {str(e)}")
    
    print(f"\n处理完成！成功处理 {processed_count}/{len(png_files)} 个文件")
