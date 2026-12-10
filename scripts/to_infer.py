from pathlib import Path
from typing import List, Dict, Any, Tuple
import logging
from Bio.SeqRecord import SeqRecord
import sys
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
        create_pair_entry,
        process_query_target_pairs,
        write_proteinx_json,
    )
except ImportError:
    from to_proteinx_input import (
        collect_a3m_mappings,
        read_fasta_sequences,
        create_pair_entry,
        process_query_target_pairs,
        write_proteinx_json,
    )

logger = logging.getLogger(__name__)


def process_for_boltz(
    query_file: Path,
    target_file: Path,
    a3m_dir: Path,
    output_dir: Path
) -> Tuple[List[Path], List[str]]:
    """
    专门为Boltz格式处理query-target配对
    
    Boltz输入格式：
    - 每个复合物一个子目录
    - 包含 {complex_name}.fasta（两条序列，ID分别为A和B）
    - 包含 msa/ 子目录，内有 A.a3m 和 B.a3m（直接复制的0.a3m文件）
    
    返回:
        (成功生成的复合物目录列表, 失败的配对描述列表)
    """
    # 1. 收集MSA映射
    logger.info(f"Scanning A3M files in {a3m_dir}...")
    a3m_map = collect_a3m_mappings(a3m_dir)
    logger.info(f"Found {len(a3m_map)} MSA entries")
    
    if not a3m_map:
        logger.error("No valid A3M files found.")
        return [], []
    
    # 2. 读取序列
    queries = read_fasta_sequences(query_file)
    targets = read_fasta_sequences(target_file)
    
    logger.info(f"Loaded {len(queries)} query sequences from {query_file}")
    logger.info(f"Loaded {len(targets)} target sequences from {target_file}")
    
    if not queries or not targets:
        logger.error("Query or target file is empty.")
        return [], []
    
    # 3. 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generated_dirs = []
    failed_pairs = []
    skipped_queries = set()
    skipped_targets = set()
    pair_count = 0
    
    # 4. 配对处理并直接生成Boltz格式
    for query in queries:
        query_seq_str = str(query.seq)
        query_hash = md5_str(query_seq_str)
        
        if query_hash not in a3m_map:
            if query.id not in skipped_queries:
                logger.warning(f"No MSA found for query: {query.id}")
                skipped_queries.add(query.id)
            continue
        
        # 获取原始0.a3m文件路径
        query_msa_path = a3m_map[query_hash] / config.A3M_FILENAME
        
        for target in targets:
            target_seq_str = str(target.seq)
            target_hash = md5_str(target_seq_str)
            
            if target_hash not in a3m_map:
                if target.id not in skipped_targets:
                    logger.warning(f"No MSA found for target: {target.id}")
                    skipped_targets.add(target.id)
                continue
            
            target_msa_path = a3m_map[target_hash] / config.A3M_FILENAME
            
            # 生成复合物名称（清理非法字符）
            pair_count += 1
            complex_name = f"complex_{pair_count:04d}_{safe_id(query.id)}_{safe_id(target.id)}"

            fasta_path = output_dir / f'{complex_name}.fasta'

            try:
                with open(fasta_path, 'w') as fasta_file:
                    fasta_file.write(f">Q|protein|{query_msa_path}\n")
                    fasta_file.write(f'{query_seq_str}\n')
                    fasta_file.write(f">T|protein|{target_msa_path}\n")
                    fasta_file.write(f"{target_seq_str}")

                generated_dirs.append(fasta_path)
                logger.debug(f"Created {complex_name}: FASTA + 2 A3M files")
                
            except Exception as e:
                logger.error(f"Error creating {complex_name}: {e}")
                failed_pairs.append(f"{query.id}_{target.id}")
    
    total_possible = len(queries) * len(targets)
    logger.info(f"Boltz input generation complete: {len(generated_dirs)}/{total_possible} complexes")
    
    return generated_dirs, failed_pairs


if __name__ == "__main__":
    import argparse
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(
        description='Generate ProteinX or Boltz input by pairing query and target sequences'
    )
    parser.add_argument('-q', '--query', type=str, required=True,
                       help='Query FASTA file (protein sequences)')
    parser.add_argument('-t', '--target', type=str, required=True,
                       help='Target FASTA file (protein sequences to pair with)')
    parser.add_argument('-a3m', '--a3m_dir', type=str, required=True,
                       help=f'Root directory containing {config.A3M_FILENAME} files')
    
    # 新增：输出格式选择
    parser.add_argument('--format', type=str, choices=['proteinx', 'boltz'], default='proteinx',
                       help='Output format: proteinx (JSON) or boltz (FASTA+A3M directories). Default: proteinx')
    parser.add_argument('-o', '--output', type=str, required=True,
                       help='Output file path (for proteinx) or output directory (for boltz)')
    
    args = parser.parse_args()
    
    if args.format == 'proteinx':
        # 执行ProteinX格式生成（原有逻辑）
        entries, failed = process_query_target_pairs(
            query_file=Path(args.query),
            target_file=Path(args.target),
            a3m_dir=Path(args.a3m_dir),
            output_file=Path(args.output)
        )
        
        if entries:
            write_proteinx_json(entries, Path(args.output))
            print(f"\n✓ Success: Generated {len(entries)} paired complexes (ProteinX format)")
            print(f"  Output: {args.output}")
        else:
            print("\n✗ Error: No valid pairs generated. Check logs and MSA availability.")
        
        if failed:
            print(f"! Warning: {len(failed)} pairs failed due to missing MSA data")
            
    elif args.format == 'boltz':
        # 执行Boltz格式生成（新增功能）
        generated_dirs, failed = process_for_boltz(
            query_file=Path(args.query),
            target_file=Path(args.target),
            a3m_dir=Path(args.a3m_dir),
            output_dir=Path(args.output)
        )
        
        if generated_dirs:
            print(f"\n✓ Success: Generated {len(generated_dirs)} Boltz input complexes")
            print(f"  Output directory: {args.output}")
            print(f"  Structure example:")
            print(f"    {args.output}/")
            print(f"    ├── complex_0001_query1_target1/")
            print(f"    │   ├── complex_0001_query1_target1.fasta")
            print(f"    │   └── msa/")
            print(f"    │       ├── A.a3m  (copied from {config.A3M_FILENAME})")
            print(f"    │       └── B.a3m  (copied from {config.A3M_FILENAME})")
            print(f"    └── ...")
        else:
            print("\n✗ Error: No valid complexes generated. Check logs and MSA availability.")
        
        if failed:
            print(f"! Warning: {len(failed)} pairs failed")
