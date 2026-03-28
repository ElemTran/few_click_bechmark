import duckdb
import numpy as np

class DuckDBWriter:
    """
    统一下层 DuckDB 持久化引擎。
    直接用 Numpy 阵列作为参数入库，抛弃多余的中转框架。
    """
    def __init__(self, db_path: str = ":memory:"):
        self.con = duckdb.connect(db_path)
        # 初始化目标评估用表
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_cells (
                dataset_name VARCHAR,
                image_id VARCHAR,
                cell_id INTEGER,
                x INTEGER,
                y INTEGER,
                gt_label INTEGER,
                vector FLOAT[]
            )
        """)

    def insert_batch(self, datasets: list, image_ids: list, cell_ids: list, 
                     xs: list, ys: list, gt_labels: list, vectors: np.ndarray):
        """流式安全插入大批量数组，并保持原生 numpy 类型"""
        
        # 将参数打包提供给 duckdb 高效插入
        self.con.execute("""
            INSERT INTO evaluation_cells
            SELECT * FROM (
                SELECT unnest(?::VARCHAR[]) as dataset_name,
                       unnest(?::VARCHAR[]) as image_id,
                       unnest(?::INTEGER[]) as cell_id,
                       unnest(?::INTEGER[]) as x,
                       unnest(?::INTEGER[]) as y,
                       unnest(?::INTEGER[]) as gt_label,
                       unnest(?) as vector
            )
        """, (datasets, image_ids, cell_ids, xs, ys, gt_labels, vectors))

    def export_to_parquet(self, output_path: str):
        """一次性将库内的数据无损转存为极速的 Parquet 分析格式"""
        print(f"[DuckDBWriter] 正在将数据持久化转储到 -> {output_path}")
        self.con.execute(f"COPY evaluation_cells TO '{output_path}' (FORMAT PARQUET)")
        
    def query(self, sql: str):
        """提供后续的查询入口能力"""
        return self.con.execute(sql).fetchall()
        
    def close(self):
        self.con.close()
