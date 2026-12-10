from pathlib import Path
from typing import List, Tuple
import logging
import sys
import csv

try:
    from . import config
    from .utils import md5_str, safe_id
except ImportError:
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    import config
    from utils import md5_str, safe_id

try:
    from .to_proteinx_input import (
        collect_a3m_mappings,
        read_fasta_sequences,
    )
except ImportError:
    from to_proteinx_input import (
        collect_a3m_mappings,
        read_fasta_sequences,
    )

logger = logging.getLogger(__name__)

def process_for_boltz_from_dir(
    fasta_dir: Path,
    pairs_file: Path,
    a3m_dir: Path,
    output_dir: Path
) -> Tuple[List[Path], List[str]]:
    """
    根据提供的配对列表，从单独的FASTA文件目录中读取序列，为Boltz格式处理配对
    """
    # 1. 收集MSA映射
    logger.info(f"Scanning A3M files in {a3m_dir}...")
    a3m_map = collect_a3m_mappings(a3m_dir)
    logger.info(f"Found {len(a3m_map)} MSA entries")
    
    if not a3m_map:
        logger.error("No valid A3M files found.")
        return [], []
    
    # 2. 读取配对文件
    pairs = []
    try:
        with open(pairs_file, 'r') as f:
            reader = csv.reader(f, delimiter='\t')
            for row in reader:
                if len(row) >= 2:
                    q_id = row[0].strip()
                    t_id = row[1].strip()
                    pairs.append((q_id, t_id))
        logger.info(f"Loaded {len(pairs)} pairs from {pairs_file}")
    except Exception as e:
        logger.error(f"Error reading pairs file: {e}")
        return [], []

    # 3. 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generated_dirs = []
    failed_pairs = []
    pair_count = 0
    
    # 4. 遍历配对列表并处理
    for q_id, t_id in pairs:
        # 假设文件名就是 ID + .fasta
        q_fasta_path = fasta_dir / f"{q_id}.fasta"
        t_fasta_path = fasta_dir / f"{t_id}.fasta"
        
        # 检查文件是否存在
        if not q_fasta_path.exists():
            logger.warning(f"Query FASTA not found: {q_fasta_path.name}")
            failed_pairs.append(f"{q_id}_{t_id} (Missing {q_id}.fasta)")
            continue
        if not t_fasta_path.exists():
            logger.warning(f"Target FASTA not found: {t_fasta_path.name}")
            failed_pairs.append(f"{q_id}_{t_id} (Missing {t_id}.fasta)")
            continue
            
        # 读取序列文件 (假设每个文件里只有1条序列，取第0个)
        q_records = read_fasta_sequences(q_fasta_path)
        t_records = read_fasta_sequences(t_fasta_path)
        
        if not q_records or not t_records:
            logger.warning(f"Empty FASTA file for {q_id} or {t_id}")
            failed_pairs.append(f"{q_id}_{t_id} (Empty FASTA)")
            continue
            
        query_seq_str = str(q_records[0].seq)
        target_seq_str = str(t_records[0].seq)
        
        # 计算 Hash 用于匹配 a3m
        query_hash = md5_str(query_seq_str)
        target_hash = md5_str(target_seq_str)
        
        # 检查 MSA 是否存在
        if query_hash not in a3m_map:
            logger.warning(f"No MSA found for query: {q_id}")
            failed_pairs.append(f"{q_id}_{t_id} (Query MSA Missing)")
            continue
            
        if target_hash not in a3m_map:
            logger.warning(f"No MSA found for target: {t_id}")
            failed_pairs.append(f"{q_id}_{t_id} (Target MSA Missing)")
            continue
        
        # 获取原始0.a3m文件绝对路径
        query_msa_path = a3m_map[query_hash] / config.A3M_FILENAME
        target_msa_path = a3m_map[target_hash] / config.A3M_FILENAME
        
        # 生成复合物名称
        pair_count += 1
        complex_name = f"complex_{pair_count:04d}_{safe_id(q_id)}_{safe_id(t_id)}"
        
        output_fasta_path = output_dir / f'{complex_name}.fasta'
        
        try:
            # 写入 Boltz 格式的 FASTA
            with open(output_fasta_path, 'w') as fasta_file:
                fasta_file.write(f">Q|protein|{query_msa_path.resolve()}\n")
                fasta_file.write(f'{query_seq_str}\n')
                fasta_file.write(f">T|protein|{target_msa_path.resolve()}\n")
                fasta_file.write(f"{target_seq_str}\n")
            
            generated_dirs.append(output_fasta_path)
            logger.debug(f"Created {complex_name}.fasta")
            
        except Exception as e:
            logger.error(f"Error creating {complex_name}: {e}")
            failed_pairs.append(f"{q_id}_{t_id} (Write Error)")
    
    logger.info(f"Boltz input generation complete: {len(generated_dirs)}/{len(pairs)} complexes successfully generated.")
    return generated_dirs, failed_pairs

if __name__ == "__main__":
    import argparse
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(
        description='Generate Boltz input FASTA files from a directory of individual FASTA files and a pairs list.'
    )
    # 输入参数已修改
    parser.add_argument('-f', '--fasta_dir', type=str, required=True,
                       help='Directory containing all individual .fasta files (e.g., /media/zlab/0042-E2C1/fasta)')
    parser.add_argument('-p', '--pairs', type=str, required=True,
                       help='TSV file containing specific pairs (Query_ID<tab>Target_ID)')
    parser.add_argument('-a3m', '--a3m_dir', type=str, required=True,
                       help='Root directory containing A3M subdirectories')
    parser.add_argument('-o', '--output', type=str, required=True,
                       help='Output directory to save the combined Boltz FASTA files')
    
    args = parser.parse_args()
    
    # 直接执行生成
    generated_files, failed = process_for_boltz_from_dir(
        fasta_dir=Path(args.fasta_dir),
        pairs_file=Path(args.pairs),
        a3m_dir=Path(args.a3m_dir),
        output_dir=Path(args.output)
    )
    
    if generated_files:
        print(f"\n✓ Success: Generated {len(generated_files)} Boltz input FASTA files")
        print(f"  Output directory: {args.output}")
    else:
        print("\n✗ Error: No valid complexes generated. Check logs and file paths.")
    
    if failed:
        print(f"! Warning: {len(failed)} pairs failed to generate:")
        for fail in failed[:5]:
            print(f"  - {fail}")
        if len(failed) > 5:
            print(f"  - ... and {len(failed)-5} more.")