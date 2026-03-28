import duckdb
import numpy as np

# 因为我们在同级 src 目录下运行，可以直接导入 vendored 的 algorithms
from algorithms.engine import RecallEngine
# 从您的项目架构引入相关内容...

def main():
    print(">>> 启动 Evaluation Pipeline (基于纯 DuckDB 架构) ...\n")
    
    # 指向 Prepare 阶段提取好存储的特征库
    parquet_path = "../data/evaluation_cells_all.parquet"
    print(f"[DuckDB] 正在建立到 {parquet_path} 的零拷贝分析连接...")
    
    con = duckdb.connect()
    
    # 模拟我们希望单独在一张 WSI (image_id='img_p_001') 上开展评测
    sql = f"""
        SELECT cell_id, vector, gt_label
        FROM read_parquet('{parquet_path}')
        WHERE image_id = 'img_p_001'
    """
    
    result = con.execute(sql).fetchdf()  # 或 fetchall()
    if len(result) == 0:
        print("尚未提取出有效测试数据，跑完 Prepare Pipeline 后重试。")
        return
        
    print(f"成功加载目标图像的 {len(result)} 个细胞节点！")
    
    # 解析出我们要喂给 AnnoProp 纯算法模块的数据结构
    # df 默认转为 Numpy 的高效形式，零复制传递
    candidate_vectors = np.vstack(result['vector'].values).astype(np.float32)
    candidate_shape_ids = result['cell_id'].values.astype(np.int32)
    ground_truths = result['gt_label'].values.astype(np.int32)
    
    # ------------- 下方为主动学习基准评测核心循环 --------------
    
    print("\n[Evaluate] 初始化 RecallEngine 算法核心引擎...")
    engine = RecallEngine(
        candidate_vectors=candidate_vectors,
        candidate_shape_ids=candidate_shape_ids
    )
    
    # 假定此处开始循环...
    # Round 1: 选择 3 个已知的细胞...
    
    print("\n算法环境搭建与接管完毕，此框架随时可扩展至万级别的图表计算！")

if __name__ == "__main__":
    main()
