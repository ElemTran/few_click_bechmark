import os
from dotenv import load_dotenv
import torch.multiprocessing as mp
from pathlib import Path
from loguru import logger

# 注册局部模块引用
from parsers.pannuke_parser import PannukeParser
from extractor.model_ops import FeatureExtractor
from storage.duckdb_writer import DuckDBWriter

# 全局变量提供给 worker 使用，避免被主进程多次初始化和共享
_worker_parser = None
_worker_extractor = None

def init_worker(gpu_queue, data_root):
    global _worker_parser, _worker_extractor
    try:
        import torch
        torch.manual_seed(0) # 设置随机种子供子进程复现
        # 获取队列中分配的 GPU ID (阻塞等待)
        gpu_id = gpu_queue.get()
        # 控制进程仅见特定的 GPU，使用 torch 官方的 set_device，避免环境变量被延迟修改导致冲突
        torch.cuda.set_device(gpu_id)
        
        _worker_parser = PannukeParser(data_root=data_root)
        _worker_extractor = FeatureExtractor(model_name="XCellFormer")
        logger.success(f"[Worker PID: {os.getpid()}] 初始化成功，已绑定至 GPU {gpu_id}")
    except Exception as e:
        logger.error(f"[Worker PID: {os.getpid()}] 初始化失败: {e}")

def process_image_task(img_id):
    """
    运行在各个子进程中的业务逻辑。
    使用 _worker_parser 解析并把 Tile 给 _worker_extractor 抽取特征。
    将纯 numpy 特征包装成列表打包返回。
    """
    global _worker_parser, _worker_extractor
    results = []
    try:
        # 实时打印正在处理的任务
        print(f"[Worker PID: {os.getpid()}] 正在处理图像 {img_id}", flush=True)
        
        parsed_count = 0
        for i, tile_feature in enumerate(_worker_parser.parse_image(img_id)):
            print(f"[Worker PID: {os.getpid()}] 图像 {img_id} 解析 Tile {i} 完成，进入 extract_tile", flush=True)
            vectors = _worker_extractor.extract_tile(tile_feature)
            print(f"[Worker PID: {os.getpid()}] 图像 {img_id} Tile {i} 特征提取完毕，准备组装返回", flush=True)
            N = len(tile_feature.cell_ids)
            if N > 0:
                results.append({
                    "datasets": [tile_feature.dataset_name] * N,
                    "img_ids": [tile_feature.image_id] * N,
                    "c_ids": tile_feature.cell_ids.tolist() if hasattr(tile_feature.cell_ids, "tolist") else tile_feature.cell_ids,
                    "xs": tile_feature.xs.tolist() if hasattr(tile_feature.xs, "tolist") else tile_feature.xs,
                    "ys": tile_feature.ys.tolist() if hasattr(tile_feature.ys, "tolist") else tile_feature.ys,
                    "gts": tile_feature.gt_labels.tolist() if hasattr(tile_feature.gt_labels, "tolist") else tile_feature.gt_labels,
                    "vectors": vectors.tolist() if hasattr(vectors, "tolist") else vectors
                })
            parsed_count += 1
        
        print(f"[Worker PID: {os.getpid()}] 图像 {img_id} 全部 {parsed_count} 个 Tile 处理结束，即将返回", flush=True)
        return img_id, True, results
    except Exception as e:
        print(f"[Worker PID: {os.getpid()}] 图像 {img_id} 异常崩溃: {e}", flush=True)
        return img_id, False, str(e)




def main():
    import torch; torch.manual_seed(0) # 设置主进程随机种子
    # 必须保证 multiprocessing 安全启动，修复 CUDA runtime 初始化死锁问题
    mp.set_start_method("spawn", force=True)
    
    logger.info(">>> 启动 Prepare Pipeline (Tile-centric 架构, 多进程多卡并行) ...")
    
    # 加载外部环境配置
    load_dotenv()
    data_root = os.getenv("PANNUKE_DATA_ROOT")
    
    # 1. 在主进程初始化 Parser 仅仅用于收集任务列表
    parser_main = PannukeParser(data_root=data_root)
    target_images = parser_main.collect_all_image_ids()
    target_images = target_images[:1000] # 按需求截断前 1000 张图用于基准验证
    
    # 主进程初始化 DuckDB 接受来自子进程的数据，因 :memory: 环境只能单进程写
    writer = DuckDBWriter() 

    # 2. 从多数据源抽取整图 Tile 级别标准化细胞数据
    # 根据用户配置：6张显卡，每张卡承担2个进程，共 12 个 Worker
    gpus_available = [0, 1, 2, 3, 4, 5]
    workers_per_gpu = 4 # 加大进程数
    
    manager = mp.Manager()
    gpu_queue = manager.Queue()
    
    total_workers = len(gpus_available) * workers_per_gpu
    for gpu_id in gpus_available:
        for _ in range(workers_per_gpu):
            gpu_queue.put(gpu_id)
            
    # 初始化进程池，指定初始化函数与分配参数
    pool = mp.Pool(
        processes=total_workers,
        initializer=init_worker,
        initargs=(gpu_queue, data_root)
    )
    
    processed_count = 0
    total_images = len(target_images)
    logger.info(f"准备开始使用 {total_workers} 个并行进程处理 {total_images} 张图像 ...")
    
    # Pool.imap_unordered 返回无需保持顺序，最大化收集吞吐
    for img_id, success, results in pool.imap_unordered(process_image_task, target_images):
        processed_count += 1
        if success:
            for res_batch in results:
                # 组装返回数据，解包并交给 DuckDB 单线程安全落库
                try:
                    writer.insert_batch(
                        datasets=res_batch["datasets"],
                        image_ids=res_batch["img_ids"],
                        cell_ids=res_batch["c_ids"],
                        xs=res_batch["xs"],
                        ys=res_batch["ys"],
                        gt_labels=res_batch["gts"],
                        vectors=res_batch["vectors"]
                    )
                except Exception as e:
                    logger.error(f"⚠️ 图像 {img_id} 结果落库 DuckDB 异常！: {e}")
                    
            if processed_count % 50 == 0 or processed_count == total_images:
                logger.success(f"进度: {processed_count}/{total_images} 已完成")
        else:
            logger.error(f"⚠️ 处理图像 {img_id} 会话失败：{results}")
            
    # 主动关闭池
    pool.close()
    pool.join()
    
    # 3. 数据处理完毕，全量刷出（Export）Parquet 供后续快速训练评估读取
    parquet_out = Path(os.getenv("EVALUATION_PARQUET_PATH", "/home/yjb/MedLabel-Vipa/few_click_bechmark/data/evaluation_cells_all.parquet"))
    # 重定向输出名以保护主文件，并标记出它属于 1000随机 版
    parquet_out = parquet_out.parent / "evaluation_cells_random_baseline_1000.parquet"
    parquet_out.parent.mkdir(parents=True, exist_ok=True)
    
    writer.export_to_parquet(str(parquet_out))
    writer.close()
    logger.success(f">>> 成功！多卡并行加速跑完，测评数据集已备好：{parquet_out}")

if __name__ == "__main__":
    main()
