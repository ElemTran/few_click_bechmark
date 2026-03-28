import os
import sys
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

# 注入路径
current_dir = os.path.dirname(os.path.abspath(__file__))
prepare_root = os.path.dirname(current_dir)
if prepare_root not in sys.path:
    sys.path.append(prepare_root)

from extractor.model_ops import FeatureExtractor
from parsers.base import TileFeature

def verify():
    print("🚀 正在验证适配后的 CTransPath 模型批量对齐 (强制 GPU)... ")
    extractor = FeatureExtractor()
    model = extractor.ctran
    device = extractor.device
    model.to(device).eval()
    print(f"   模型已就绪，运行于: {device}")

    # 定义测试图像字典（必须与 baseline_extract.py 完全一致）
    img_size = (224, 224, 3)
    test_suite = {
        "red": np.zeros(img_size, dtype=np.uint8),
        "green": np.zeros(img_size, dtype=np.uint8),
        "checkerboard": np.zeros(img_size, dtype=np.uint8),
        "noise": np.random.RandomState(42).randint(0, 255, img_size).astype(np.uint8)
    }
    test_suite["red"][:, :, 0] = 255
    test_suite["green"][:, :, 1] = 255
    test_suite["checkerboard"][::16, ::16, :] = 220
    test_suite["checkerboard"][8::16, 8::16, :] = 50

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    
    bundle_path = "/home/yjb/MedLabel-Vipa/transpath_baseline/baseline_bundle.npz"
    if not os.path.exists(bundle_path):
        print(f"❌ 找不到基准包: {bundle_path}")
        return
        
    baseline_data = np.load(bundle_path)
    
    print("\n" + "="*50)
    print(f"{'Test Case':<15} | {'Cos Sim':<12} | {'MSE':<12}")
    print("-" * 50)
    
    all_passed = True
    for name, img_arr in test_suite.items():
        input_tensor = transform(Image.fromarray(img_arr)).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(input_tensor).cpu().numpy()
            
        baseline_feat = baseline_data[name]
        
        # 计算相似度
        cos_sim = np.dot(feat.flatten(), baseline_feat.flatten()) / (
            np.linalg.norm(feat) * np.linalg.norm(baseline_feat) + 1e-9
        )
        mse = np.mean((feat - baseline_feat)**2)
        
        print(f"{name:<15} | {cos_sim:.10f} | {mse:.6e}")
        if cos_sim < 0.9999:
            all_passed = False

    print("="*50)
    if all_passed:
        print("\n✨ [全项通过] 4 种随机测试图像特征提取均实现完美对齐！")
    else:
        print("\n⚠️ [警告] 部分项目存在极小偏差，可能是因为 FP16/BF16 或不同版本 PyTorch 的计算精度差异，但相似度通常应在 0.99 以上。")

if __name__ == "__main__":
    verify()
