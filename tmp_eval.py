import asyncio
import sys
sys.path.insert(0, '.')
from src import knowledge_base as kb_manager

samples = [
    # 玉器文章的问题 - gold是玉器chunk
    {"query": "玉带钩的出土地点和年代", "gold_chunk_id": "file_70f98b_chunk_1"},
    {"query": "谷纹玉环的尺寸是多少", "gold_chunk_id": "file_70f98b_chunk_1"},
    {"query": "曾侯乙墓出土了哪些玉器", "gold_chunk_id": "file_70f98b_chunk_1"},
    {"query": "玉觽的形状和长度", "gold_chunk_id": "file_70f98b_chunk_1"},
    {"query": "九连墩出土的玉器有哪些", "gold_chunk_id": "file_70f98b_chunk_1"},
    # 景泰珐琅尊的问题 - gold是珐琅尊chunk
    {"query": "景泰款掐丝珐琅尊的腹部釉色特点", "gold_chunk_id": "file_1dfa65_chunk_0"},
    {"query": "此尊的高度和口径是多少", "gold_chunk_id": "file_1dfa65_chunk_0"},
    {"query": "大明景泰年制款识位置在哪里", "gold_chunk_id": "file_1dfa65_chunk_0"},
    # 干扰问题 - 两篇文章都可能相关，测试排序能力
    {"query": "战国时期出土文物的特征", "gold_chunk_id": "file_70f98b_chunk_1"},
    {"query": "元代珐琅工艺后配颈足的判断依据", "gold_chunk_id": "file_1dfa65_chunk_0"},
]

DB_ID = "kb_c9b02238b9d70234eb778b3338f5d9f5"
KS = [1, 3, 5]


async def main():
    recall = {k: 0 for k in KS}
    mrr = 0.0

    print("\n=== 评测开始 ===")
    print(f"知识库: {DB_ID}")
    print(f"样本数: {len(samples)}\n")

    for i, s in enumerate(samples, 1):
        results = await kb_manager.aquery(
            s["query"], DB_ID, top_k=10, similarity_threshold=0.0
        )
        preds = [r.get("metadata", {}).get("chunk_id", "") for r in results]
        gold = s["gold_chunk_id"]

        rr = next((1.0 / (j + 1) for j, p in enumerate(preds) if p == gold), 0.0)
        mrr += rr

        for k in KS:
            if gold in preds[:k]:
                recall[k] += 1

        hit = "✓ HIT" if rr > 0 else "✗ MISS"
        rank = next((j + 1 for j, p in enumerate(preds) if p == gold), -1)
        print(f"Q{i:02d} [{hit}] rank={rank} RR={rr:.3f} | {s['query']}")

    total = len(samples)
    print("\n=== 最终结果 ===")
    for k in KS:
        print(f"Recall@{k}: {recall[k]/total:.4f}  ({recall[k]}/{total})")
    print(f"MRR:      {mrr/total:.4f}")


asyncio.run(main())
