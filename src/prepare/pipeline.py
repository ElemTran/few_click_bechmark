import os
from pathlib import Path

# 注册局部模块引用
from parsers.pannuke_parser import PannukeParser
from extractor.model_ops import FeatureExtractor
from storage.duckdb_writer import DuckDBWriter

def main():
    print(">>> 启动 Prepare Pipeline (模块化架构) ...\n")
    
    # 1. 实例化核心组件
    # 对特定的数据集选用对应 Parser
    parser = PannukeParser(data_root="/dummy/path")
    # 初始化病理大模型提取特征
    extractor = FeatureExtractor(model_name="Phikon")
    # 初始化DuckDB底层写入
    writer = DuckDBWriter() # 默认先在内存建临时库

    # 模拟读取CSV文件确定的目标图像ID列表
    target_images = ["img_p_001", "img_p_002"]
    
    # 设定批处理缓冲阀值
    BATCH_SIZE = 128
    buffer = []

    # 2. 从多数据源抽取标准化细胞并落盘
    for img_id in target_images:
        for cell_feature in parser.parse_image(img_id):
            buffer.append(cell_feature)
            
            if len(buffer) >= BATCH_SIZE:
                _process_and_write(buffer, extractor, writer)
                buffer.clear()
                
    # 处理最后剩余的缓冲数据
    if buffer:
        _process_and_write(buffer, extractor, writer)

    # 3. 数据齐备，全量刷出（Export）Parquet 
    output_dir = Path("../../data")
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_out = output_dir / "evaluation_cells_all.parquet"
    
    writer.export_to_parquet(str(parquet_out))
    writer.close()
    print(f"\n>>> 成功！测评数据集已备好：{parquet_out}")


def _process_and_write(buffer, extractor, writer):
    """流水线加工站：提取特征 + 插入数据库"""
    # 切分字段
    datasets = [b.dataset_name for b in buffer]
    img_ids = [b.image_id for b in buffer]
    c_ids = [b.cell_id for b in buffer]
    xs = [b.x for b in buffer]
    ys = [b.y for b in buffer]
    gts = [b.gt_label for b in buffer]
    rois = [b.roi_image for b in buffer]
    
    # 模型前向计算出向量
    vectors = extractor.extract_batch(rois)
    
    # 无缝交给 DuckDB 落库
    writer.insert_batch(datasets, img_ids, c_ids, xs, ys, gts, vectors)


if __name__ == "__main__":
    main()
