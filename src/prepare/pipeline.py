import os
from pathlib import Path

# 注册局部模块引用
from parsers.pannuke_parser import PannukeParser
from extractor.model_ops import FeatureExtractor
from storage.duckdb_writer import DuckDBWriter

def main():
    print(">>> 启动 Prepare Pipeline (Tile-centric 架构) ...\n")
    
    # 1. 实例化核心组件
    # 对特定的数据集选用对应 Parser
    parser = PannukeParser(data_root="/medical-data/yj/dataset/pannuke")
    # 初始化病理大模型提取特征 (配置为并联模型 XCellFormer)
    extractor = FeatureExtractor(model_name="XCellFormer")
    # 初始化DuckDB底层写入
    writer = DuckDBWriter() # 默认先在内存建临时库

    # 仅作演示：目标图像ID列表，这里列出 Pannuke 的 Fold1 中的两个文件
    target_images = ["1_0", "1_10"]
    
    # 2. 从多数据源抽取整图 Tile 级别标准化细胞数据
    for img_id in target_images:
        # parser.parse_image(img_id) 通过 yield 返出一个 TileFeature 实例 
        # (里面包含该图全部 N 个细胞的所有信息)
        for tile_feature in parser.parse_image(img_id):
            _process_and_write_tile(tile_feature, extractor, writer)
            
    # 3. 数据齐备，全量刷出（Export）Parquet 
    output_dir = Path("../../data")
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_out = output_dir / "evaluation_cells_all.parquet"
    
    writer.export_to_parquet(str(parquet_out))
    writer.close()
    print(f"\n>>> 成功！测评数据集已备好：{parquet_out}")


def _process_and_write_tile(tile_feature, extractor, writer):
    """流水线加工站：直接向 extractor 提供整个 TileFeature 获取所有向量，然后插入数据库"""
    
    N = len(tile_feature.cell_ids)
    if N == 0:
        return
        
    print(f"正在处理图像 {tile_feature.image_id} - 共计提取 {N} 个有效细胞交互特征")
        
    # 模型前向计算出所有 N 个细胞交互后的分类/特征向量
    vectors = extractor.extract_tile(tile_feature)
    
    # 切分字段构造基础元数据
    datasets = [tile_feature.dataset_name] * N
    img_ids = [tile_feature.image_id] * N
    c_ids = tile_feature.cell_ids
    xs = tile_feature.xs
    ys = tile_feature.ys
    gts = tile_feature.gt_labels
    
    # 无缝交给 DuckDB 落库
    writer.insert_batch(datasets, img_ids, c_ids, xs, ys, gts, vectors)

if __name__ == "__main__":
    main()

