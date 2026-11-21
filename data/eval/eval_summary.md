# Evaluation Summary - BBC News Intelligence RAG Benchmark (v1)

- **Corpus Coverage:** `2024-05-01 to 2024-07-31` (`4,277` BBC News articles / `10,870` chunks)
- **Local LLM (Parser & Generator):** `qwen3.5:4b` (via Ollama, `temperature=0.0`)
- **LLM Judge:** `gpt-6.1-terra` (via OpenAI API)
- **Questions Evaluated:** `50` (`41` answerable, `9` unanswerable)
- **Generated (UTC):** `2026-11-21T10:33:28Z`

## 1. Overall A/B Comparison

| Metric | Baseline Vector Search (Top-5) | Filtered + Reranked RAG | Delta |
| :--- | :---: | :---: | :---: |
| **Retrieval Hit Rate@5** *(answerable)* | 95.1% | **100.0%** | +4.9 pp |
| **Retrieval MRR@5** *(answerable)* | 0.882 | **0.976** | +0.094 |
| **Citation Accuracy** *(answerable)* | 92.7% | **100.0%** | +7.3 pp |
| **Key Fact Recall** *(answerable)* | 85.0% | **95.1%** | +10.2 pp |
| **Abstention Accuracy** *(all 50)* | 98.0% | **100.0%** | +2.0 pp |
| **Unanswerable Abstention Rate** *(out-of-scope)* | 100.0% | **100.0%** | 0.0 pp |
| **False Abstention Rate** *(lower is better)* | 2.4% | **0.0%** | -2.4 pp (better) |
| **Faithfulness (LLM Judge)** *(all 50)* | 84.0% | **92.0%** | +8.0 pp |
| **Answer Relevance (LLM Judge)** *(all 50)* | 92.0% | **99.0%** | +7.0 pp |
| **Median Latency** | 3777 ms | 5122 ms | +1345 ms |

## 2. Breakdown by Question Slice

| Slice | Questions | Mode | Hit Rate@5 | MRR@5 | Citation Acc. | Abstention Acc. | Faithfulness | Answer Relevance |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Time & Category Bounded** | 26 | Baseline Vector | 92.3% | 0.833 | 88.5% | 96.2% | 76.9% | 88.5% |
| **Time & Category Bounded** | 26 | **Filtered + Reranked** | **100.0%** | **0.962** | **100.0%** | **100.0%** | **92.3%** | **100.0%** |
| **General Factual** | 15 | Baseline Vector | 100.0% | 0.967 | 100.0% | 100.0% | 86.7% | 93.3% |
| **General Factual** | 15 | **Filtered + Reranked** | **100.0%** | **1.000** | **100.0%** | **100.0%** | **86.7%** | **96.7%** |
| **Unanswerable / Out-of-Scope** | 9 | Baseline Vector | N/A | N/A | N/A | 100.0% | 100.0% | 100.0% |
| **Unanswerable / Out-of-Scope** | 9 | **Filtered + Reranked** | **N/A** | N/A | **N/A** | **100.0%** | **100.0%** | **100.0%** |
