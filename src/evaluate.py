import duckdb
import numpy as np
import os
import json
import time
from datetime import datetime
from dotenv import load_dotenv
import matplotlib.pyplot as plt

# 导入算法模块
from algorithms.engine import RecallEngine
from algorithms.models.prototype import PrototypeModel
from algorithms.models.svm import SVMModel

class BenchmarkRunner:
    def __init__(self, parquet_path, test_labels=[1, 2, 3], scale=1.0, seed=42):
        self.parquet_path = parquet_path
        self.test_labels = test_labels # 参与标注的目标类别
        self.scale = scale
        self.seed = seed
        np.random.seed(seed)
        
        os.makedirs("results", exist_ok=True)
        os.makedirs("docs/report", exist_ok=True)
        
        print(f"\n[Benchmarker] 正在加载全量数据 (Scale={scale})...")
        self._load_data()

    def _load_data(self):
        con = duckdb.connect()
        query = f"SELECT cell_id, vector, gt_label FROM read_parquet('{self.parquet_path}')"
        res = con.execute(query).fetchall()
        
        self.cell_ids = np.array([r[0] for r in res], dtype=np.int32)
        self.vectors = np.vstack([r[1] for r in res]).astype(np.float32)
        self.gt_labels = np.array([r[2] for r in res], dtype=np.int32)
        
        if self.scale < 1.0:
            n = len(self.cell_ids)
            idx = np.random.choice(n, int(n * self.scale), replace=False)
            self.cell_ids = self.cell_ids[idx]
            self.vectors = self.vectors[idx]
            self.gt_labels = self.gt_labels[idx]
            
        print(f"数据加载完毕: {len(self.cell_ids)} 条记录")

    def evaluate_performance(self, prob_dict, gt_labels, labels_to_eval, eval_top_k=1000):
        """局部性能评估：专注于每个类别最相似的前 K 个样本，计算局部准确率和指标。"""
        all_aps = []
        all_p10 = []
        all_p20 = []
        all_p50 = []
        
        for lid in labels_to_eval:
            probs = prob_dict[lid]
            gt_binary = (gt_labels == lid).astype(np.int32)
            
            # 只取前 eval_top_k 名进行评估（局部视野）
            sort_idx = np.argsort(probs)[::-1][:eval_top_k]
            gt_sorted = gt_binary[sort_idx]
            
            pos_indices = np.where(gt_sorted == 1)[0]
            if len(pos_indices) == 0:
                all_aps.append(0); all_p10.append(0); all_p20.append(0); all_p50.append(0)
                continue
            
            # 局部 AP (衡量在前 K 名中的排序质量)
            precisions = (np.arange(len(pos_indices)) + 1) / (pos_indices + 1)
            all_aps.append(np.mean(precisions))
            
            # P@K (针对前 K 名固定位置的精准度)
            for k, target_list in zip([10, 20, 50], [all_p10, all_p20, all_p50]):
                kv = min(k, len(gt_sorted))
                target_list.append(np.sum(gt_sorted[:kv]) / kv)
                
        return {
            "ap": float(np.mean(all_aps)),
            "p10": float(np.mean(all_p10)),
            "p20": float(np.mean(all_p20)),
            "p50": float(np.mean(all_p50))
        }

    def run_joint_simulation(self, model_cfg, strategy='active', budget=60):
        """多类别同步仿真：步长延长至 60。"""
        labeled_indices = []
        labeled_labels = [] # 记录样本对应的真实类别
        
        # 1. 冷启动：每个类别各选 1 个样本
        for lid in self.test_labels:
            candidates = np.where(self.gt_labels == lid)[0]
            sel = np.random.choice(candidates, 1)[0]
            labeled_indices.append(sel)
            labeled_labels.append(lid)
            
        history = []
        current_clicks = len(labeled_indices)
        
        for click in range(current_clicks, budget + 1):
            start_time = time.perf_counter()
            
            # 构建当前的训练矩阵 (多类联合)
            label_mats = {}
            for idx, lid in zip(labeled_indices, labeled_labels):
                if lid not in label_mats: label_mats[lid] = []
                label_mats[lid].append(self.vectors[idx])
            
            # 转为 numpy
            label_matrices = {k: np.vstack(v) for k, v in label_mats.items()}
            
            # 初始化 Engine (多类视角)
            engine = RecallEngine(
                candidate_vectors=self.vectors,
                candidate_shape_ids=self.cell_ids,
                model_override=model_cfg['model']
            )
            
            # 推理：获取所有类别的概率
            predictions = engine.predict(label_matrices)
            prob_dict = {lid: predictions[lid].probabilities for lid in self.test_labels}
            
            # 性能评估
            metrics = self.evaluate_performance(prob_dict, self.gt_labels, self.test_labels)
            
            # 记录耗时
            total_time = (time.perf_counter() - start_time) * 1000
            metrics['click'] = click
            metrics['time_ms'] = total_time
            history.append(metrics)
            
            # 采样下一个 (Next Click)
            if click < budget:
                next_idx = None
                if strategy == 'active':
                    # 请求更多的推荐，以便排除已标注的
                    recs = engine.recommend(prob_dict, budget=min(20, len(self.cell_ids)))
                    labeled_ids_set = set(self.cell_ids[labeled_indices])
                    for r in recs:
                        if r['shape_id'] not in labeled_ids_set:
                            next_idx = np.where(self.cell_ids == r['shape_id'])[0][0]
                            break
                
                # 如果 active 没选到（或 random 策略），则随机选一个未标注的
                if next_idx is None:
                    remaining = list(set(range(len(self.cell_ids))) - set(labeled_indices))
                    next_idx = np.random.choice(remaining, 1)[0]
                
                # 用户标注（从真值获取）
                labeled_indices.append(next_idx)
                labeled_labels.append(self.gt_labels[next_idx])
                
        return history

def run_benchmarks():
    load_dotenv()
    parquet_path = os.getenv("EVALUATION_PARQUET_PATH")
    
    scales = [0.1]
    test_labels = [1, 2, 3] # 测试多类交替标注
    
    models = [
        {'name': 'Prototype (Cosine)', 'model': PrototypeModel(metric_class_name='cosine', cluster_min_size=10)},
        {'name': 'Prototype (Weighted)', 'model': PrototypeModel(metric_class_name='weighted_euclidean', cluster_min_size=10)},
        {'name': 'Prototype (Mahalanobis)', 'model': PrototypeModel(metric_class_name='mahalanobis', cluster_min_size=10)}
    ]
    
    strategies = ['random', 'active']
    all_results = []
    
    for scale in scales:
        runner = BenchmarkRunner(parquet_path, test_labels=test_labels, scale=scale)
        for model_cfg in models:
            for strategy in strategies:
                print(f"Executing Multi-label Simulation: {model_cfg['name']} | Strategy: {strategy}")
                # 调整：减少重复次数以加快进度，主要看变化趋势
                n_runs = 2
                multi_run_history = []
                for r in range(n_runs):
                    print(f"  > Run {r+1}/{n_runs}...")
                    hist = runner.run_joint_simulation(model_cfg, strategy=strategy, budget=60)
                    multi_run_history.append(hist)
                
                # 跨 Run 聚合
                avg_history = []
                for i in range(len(multi_run_history[0])):
                    click = multi_run_history[0][i]['click']
                    ap = np.mean([run[i]['ap'] for run in multi_run_history])
                    p10 = np.mean([run[i]['p10'] for run in multi_run_history])
                    p20 = np.mean([run[i]['p20'] for run in multi_run_history])
                    p50 = np.mean([run[i]['p50'] for run in multi_run_history])
                    time_ms = np.mean([run[i]['time_ms'] for run in multi_run_history])
                    avg_history.append({'click': click, 'ap': ap, 'p10': p10, 'p20': p20, 'p50': p50, 'time_ms': time_ms})
                
                all_results.append({
                    'scale': scale,
                    'model': model_cfg['name'],
                    'strategy': strategy,
                    'history': avg_history
                })

    # 保存路径规划
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    res_dir = f"results/{timestamp}"
    report_dir = f"docs/report/{timestamp}"
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    # 1. 保存 JSON
    data_file = f"{res_dir}/benchmark_data.json"
    with open(data_file, 'w') as f: json.dump(all_results, f, indent=2)
    
    # 2. 绘图：独立专题文件
    metric_names = ['ap', 'p10', 'p20', 'p50']
    display_names = {'ap': 'mAP', 'p10': 'P@10', 'p20': 'P@20', 'p50': 'P@50'}
    saved_plots = {}
    for m in metric_names:
        plt.figure(figsize=(10, 6))
        for res in all_results:
            clicks = [h['click'] for h in res['history']]
            vals = [h[m] for h in res['history']]
            plt.plot(clicks, vals, marker='o', label=f"{res['model']} ({res['strategy']})")
        plt.title(f"Joint Multi-label {display_names[m]} Evolution (@Top-1000 Pool)")
        plt.xlabel("Number of Clicks (Total)")
        plt.ylabel(display_names[m])
        plt.grid(True); plt.legend(); plt.tight_layout()
        fname = f"{res_dir}/curve_{m}.png"
        plt.savefig(fname); plt.close()
        saved_plots[m] = fname

    print(f"\n[Results] Archive directory created: {res_dir}")
    print(f"[Results] Data saved to {data_file}")
    
if __name__ == "__main__":
    run_benchmarks()
