"""
离线评估检索效果（Recall@k / MRR）。

用法示例：
python test/eval_retrieval_offline.py --dataset test/eval_samples.jsonl --db-id <YOUR_DB_ID> --top-k 10
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
os.chdir(project_root)
sys.path.insert(0, str(project_root))
script_dir = Path(__file__).parent


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                samples.append(item)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 解析失败，第 {line_no} 行: {exc}") from exc
    return samples


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"评测集不存在: {path}")
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON 评测集必须是数组")
        return data
    raise ValueError("仅支持 .jsonl 或 .json")


def resolve_dataset_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    # 依次尝试：当前工作目录 -> 脚本目录 -> 项目根目录
    candidates = [Path.cwd() / path, script_dir / path, project_root / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    # 返回默认候选，交由后续报错给出路径
    return candidates[0]


def normalize_gold_ids(sample: dict[str, Any]) -> list[str]:
    if "gold_chunk_ids" in sample and isinstance(sample["gold_chunk_ids"], list):
        return [str(x) for x in sample["gold_chunk_ids"] if x]
    if "gold_chunk_id" in sample and sample["gold_chunk_id"]:
        return [str(sample["gold_chunk_id"])]
    return []


def validate_samples(samples: list[dict[str, Any]]) -> None:
    if not samples:
        raise ValueError("评测集为空")
    for idx, sample in enumerate(samples, start=1):
        if "query" not in sample or not str(sample["query"]).strip():
            raise ValueError(f"第 {idx} 条样本缺少 query")
        if not normalize_gold_ids(sample):
            raise ValueError(f"第 {idx} 条样本缺少 gold_chunk_id 或 gold_chunk_ids")


def reciprocal_rank(pred_chunk_ids: list[str], gold_ids: set[str]) -> float:
    for rank, chunk_id in enumerate(pred_chunk_ids, start=1):
        if chunk_id in gold_ids:
            return 1.0 / rank
    return 0.0


async def evaluate(
    samples: list[dict[str, Any]],
    kb_manager: Any,
    db_id: str,
    top_k: int,
    ks: list[int],
    similarity_threshold: float,
) -> dict[str, Any]:
    recall_hits = {k: 0 for k in ks}
    mrr_sum = 0.0
    per_sample: list[dict[str, Any]] = []

    for idx, sample in enumerate(samples, start=1):
        query = str(sample["query"]).strip()
        gold_ids = set(normalize_gold_ids(sample))

        results = await kb_manager.aquery(
            query_text=query,
            db_id=db_id,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        pred_chunk_ids = [
            str(item.get("metadata", {}).get("chunk_id"))
            for item in results
            if item.get("metadata", {}).get("chunk_id")
        ]

        for k in ks:
            top_pred = pred_chunk_ids[:k]
            if any(chunk_id in gold_ids for chunk_id in top_pred):
                recall_hits[k] += 1

        rr = reciprocal_rank(pred_chunk_ids, gold_ids)
        mrr_sum += rr

        per_sample.append(
            {
                "index": idx,
                "query": query,
                "gold_chunk_ids": sorted(gold_ids),
                "pred_chunk_ids": pred_chunk_ids,
                "rr": rr,
            }
        )

    total = len(samples)
    metrics = {f"Recall@{k}": recall_hits[k] / total for k in ks}
    metrics["MRR"] = mrr_sum / total
    return {"total": total, "metrics": metrics, "details": per_sample}


def parse_ks(raw: str) -> list[int]:
    ks = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0:
            raise ValueError("k 必须 > 0")
        ks.append(value)
    if not ks:
        raise ValueError("至少提供一个 k")
    return sorted(set(ks))


async def main() -> None:
    parser = argparse.ArgumentParser(description="离线评估检索效果（Recall@k / MRR）")
    parser.add_argument("--dataset", required=True, help="评测集路径（.jsonl 或 .json）")
    parser.add_argument("--db-id", required=True, help="目标知识库 db_id")
    parser.add_argument("--top-k", type=int, default=10, help="检索 top_k，默认 10")
    parser.add_argument("--ks", default="1,3,5,10", help="Recall 的 k 列表，逗号分隔，默认 1,3,5,10")
    parser.add_argument("--similarity-threshold", type=float, default=0.0, help="相似度阈值，默认 0.0")
    parser.add_argument("--save-details", default="", help="可选，保存明细结果到 JSON 文件")
    args = parser.parse_args()

    dataset_path = resolve_dataset_path(args.dataset)
    samples = load_dataset(dataset_path)
    validate_samples(samples)

    if args.top_k <= 0:
        raise ValueError("--top-k 必须 > 0")
    ks = parse_ks(args.ks)
    if max(ks) > args.top_k:
        raise ValueError(f"--ks 中最大值不能超过 --top-k（当前 top-k={args.top_k}）")

    # 延迟导入，避免 --help 时触发配置初始化
    from src import knowledge_base as kb_manager  # noqa: E402

    report = await evaluate(
        samples=samples,
        kb_manager=kb_manager,
        db_id=args.db_id,
        top_k=args.top_k,
        ks=ks,
        similarity_threshold=args.similarity_threshold,
    )

    print("\n=== 离线检索评估结果 ===")
    print(f"样本数: {report['total']}")
    for name, value in report["metrics"].items():
        print(f"{name}: {value:.4f}")

    if args.save_details:
        save_path = Path(args.save_details)
        save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"明细已保存: {save_path}")


if __name__ == "__main__":
    asyncio.run(main())
