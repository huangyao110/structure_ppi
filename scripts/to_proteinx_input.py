from pathlib import Path
from typing import List, Dict, Any, Tuple
import logging
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
import json
import sys
try:
    from . import config
    from .msa_cache import alignment_files
    from .utils import md5_str, read_hash_dir_map
except ImportError:
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    import config
    from msa_cache import alignment_files
    from utils import md5_str, read_hash_dir_map

logger = logging.getLogger(__name__)


def resolve_msa_precomputed_dir(msa_root_dir: Path) -> Path:
    nested_dir = msa_root_dir / Path(config.MSA_SERVER_A3M_FILENAME).stem
    if nested_dir.exists() and nested_dir.is_dir():
        return nested_dir
    return msa_root_dir


def collect_a3m_mappings(a3m_root: Path) -> Dict[str, Path]:
    """
    收集A3M目录下所有序列hash到MSA目录的映射。

    TSV (hash_dir_map.tsv) 作为加速提示加载；磁盘上 rglob 到的 0.a3m
    才是权威来源，TSV 缺失或过期的条目会被磁盘扫描补齐。

    Returns:
        {sequence_hash: msa_directory_path}
    """
    a3m_map: Dict[str, Path] = {}
    if not a3m_root.exists():
        logger.error(f"A3M directory does not exist: {a3m_root}")
        return a3m_map

    tsv_map = read_hash_dir_map(a3m_root)
    if tsv_map:
        logger.info("Loaded %d entries from %s", len(tsv_map), config.MSA_INDEX_FILENAME)
        a3m_map.update(tsv_map)

    known_dirs = set()
    for p in a3m_map.values():
        try:
            known_dirs.add(Path(p).resolve())
        except OSError:
            continue

    added = 0
    for a3m_file in alignment_files(a3m_root):
        if not a3m_file.is_file():
            continue
        msa_dir = a3m_file.parent
        if msa_dir.resolve() in known_dirs:
            continue
        try:
            records = list(SeqIO.parse(a3m_file, "fasta"))
            if not records:
                continue
            seq_hash = md5_str(str(records[0].seq))
            if seq_hash in a3m_map:
                continue
            a3m_map[seq_hash] = msa_dir
            added += 1
        except Exception as e:
            logger.warning(f"Error reading {a3m_file}: {e}")
            continue

    if added:
        logger.info(
            f"Disk scan added {added} entries not in TSV (total {len(a3m_map)})"
        )

    return a3m_map


def read_fasta_sequences(fasta_path: Path) -> List[SeqRecord]:
    """读取FASTA文件中的所有序列"""
    if not fasta_path.exists():
        logger.error(f"FASTA file not found: {fasta_path}")
        return []
    
    try:
        return list(SeqIO.parse(fasta_path, "fasta"))
    except Exception as e:
        logger.error(f"Error parsing {fasta_path}: {e}")
        return []


def create_pair_entry(
    query_seq: SeqRecord, 
    target_seq: SeqRecord,
    query_msa_dir: Path,
    target_msa_dir: Path
) -> Dict[str, Any]:
    """
    创建query-target配对的ProteinX输入entry
    
    格式参考example.json中的complex结构（如7wux包含多个proteinChain）
    """
    query_msa_dir = resolve_msa_precomputed_dir(query_msa_dir)
    target_msa_dir = resolve_msa_precomputed_dir(target_msa_dir)
    if not query_msa_dir.exists():
        raise FileNotFoundError(f"Query MSA directory does not exist: {query_msa_dir}")
    if not target_msa_dir.exists():
        raise FileNotFoundError(f"Target MSA directory does not exist: {target_msa_dir}")

    entry = {
        "name": f"{query_seq.id}_{target_seq.id}",
        "sequences": [
            {
                "proteinChain": {
                    "sequence": str(query_seq.seq),
                    "count": 1,
                    "msa": {
                        "precomputed_msa_dir": str(query_msa_dir.absolute()),
                        "pairing_db": "uniref100"
                    }
                }
            },
            {
                "proteinChain": {
                    "sequence": str(target_seq.seq),
                    "count": 1,
                    "msa": {
                        "precomputed_msa_dir": str(target_msa_dir.absolute()),
                        "pairing_db": "uniref100"
                    }
                }
            }
        ]
    }
    return entry


def process_query_target_pairs(
    query_file: Path,
    target_file: Path,
    a3m_dir: Path,
    output_file: Path
) -> Tuple[List[Dict], List[str]]:
    """
    处理query和target文件的配对
    
    逻辑：
    1. 读取所有query序列和target序列
    2. 笛卡尔积配对（每个query vs 每个target）
    3. 检查两者是否都有预计算的MSA
    4. 生成配对JSON
    
    Returns:
        (成功生成的entries列表, 失败的配对描述列表)
    """
    # 1. 收集MSA映射
    logger.info(f"Scanning A3M files in {a3m_dir}...")
    a3m_map = collect_a3m_mappings(a3m_dir)
    logger.info(f"Found {len(a3m_map)} MSA entries")
    
    if not a3m_map:
        logger.error("No valid A3M files found. Please check the directory structure.")
        return [], []
    
    # 2. 读取序列
    queries = read_fasta_sequences(query_file)
    targets = read_fasta_sequences(target_file)
    
    logger.info(f"Loaded {len(queries)} query sequences from {query_file}")
    logger.info(f"Loaded {len(targets)} target sequences from {target_file}")
    
    if not queries or not targets:
        logger.error("Query or target file is empty.")
        return [], []
    
    # 3. 配对处理
    entries = []
    failed_pairs = []
    skipped_queries = set()
    skipped_targets = set()
    
    for query in queries:
        query_seq_str = str(query.seq)
        query_hash = md5_str(query_seq_str)
        
        # 检查query是否有MSA
        if query_hash not in a3m_map:
            if query.id not in skipped_queries:
                logger.warning(f"No MSA found for query: {query.id} (hash: {query_hash[:8]}...)")
                skipped_queries.add(query.id)
            continue
        
        query_msa_dir = a3m_map[query_hash]
        
        for target in targets:
            target_seq_str = str(target.seq)
            target_hash = md5_str(target_seq_str)
            
            # 检查target是否有MSA
            if target_hash not in a3m_map:
                if target.id not in skipped_targets:
                    logger.warning(f"No MSA found for target: {target.id} (hash: {target_hash[:8]}...)")
                    skipped_targets.add(target.id)
                continue
            
            target_msa_dir = a3m_map[target_hash]
            
            # 创建配对entry
            entry = create_pair_entry(query, target, query_msa_dir, target_msa_dir)
            entries.append(entry)
            logger.debug(f"Created pair: {entry['name']}")
    
    # 4. 统计
    total_possible = len(queries) * len(targets)
    success_count = len(entries)
    fail_count = total_possible - success_count
    
    logger.info(f"Pairing complete: {success_count}/{total_possible} pairs generated successfully")
    if fail_count > 0:
        logger.info(f"Skipped {len(skipped_queries)} queries and {len(skipped_targets)} targets due to missing MSA")
    
    return entries, failed_pairs


def write_proteinx_json(entries: List[Dict], output_file: Path):
    """写入ProteinX格式的JSON文件"""
    if not entries:
        logger.warning("No entries to write.")
        return
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(entries, f, indent=4, ensure_ascii=False)
    
    logger.info(f"Successfully wrote {len(entries)} entries to {output_file}")


if __name__ == "__main__":
    import argparse
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(
        description='Generate ProteinX input JSON by pairing query and target sequences'
    )
    parser.add_argument('-q', '--query', type=str, required=True,
                       help='Query FASTA file (protein sequences)')
    parser.add_argument('-t', '--target', type=str, required=True,
                       help='Target FASTA file (protein sequences to pair with)')
    parser.add_argument('-a3m', '--a3m_dir', type=str, required=True,
                       help=f'Root directory containing {config.A3M_FILENAME} files')
    parser.add_argument('-o', '--output', type=str, required=True,
                       help='Output JSON file path')
    
    args = parser.parse_args()
    
    # 执行
    entries, failed = process_query_target_pairs(
        query_file=Path(args.query),
        target_file=Path(args.target),
        a3m_dir=Path(args.a3m_dir),
        output_file=Path(args.output)
    )
    
    # 写入
    if entries:
        write_proteinx_json(entries, Path(args.output))
        print(f"\nSuccess: Generated {len(entries)} paired complexes")
        print(f"Output: {args.output}")
    else:
        print("\nError: No valid pairs generated. Check logs and MSA availability.")
    
    if failed:
        print(f"Warning: {len(failed)} pairs failed due to missing MSA data")
