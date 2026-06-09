# RAGAS + LangSmith Evaluation Project

End-to-end RAG pipeline evaluation using RAGAS metrics and LangSmith tracing/experiments.

## Project Structure

```
ragas-langsmith-eval/
├── notebooks/
│   ├── 01_ragas_basics.ipynb          # RAGAS metrics + synthetic test gen
│   ├── 02_ragas_with_langchain.ipynb  # Real RAG pipeline + RAGAS eval
│   └── 03_langsmith_tracing_eval.ipynb # LangSmith tracing + experiments
├── src/
│   ├── rag_pipeline.py        # LangChain RAG chain with @traceable
│   ├── ragas_evaluator.py     # RAGAS evaluation runner
│   └── langsmith_logger.py    # LangSmith dataset + experiment runner
├── data/
│   └── sample_qa.json         # Sample QA evaluation dataset
├── .env.example               # Required environment variables
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Fill in OPENAI_API_KEY and LANGCHAIN_API_KEY in .env
```

Get your LangSmith API key at: https://smith.langchain.com

## RAGAS Metrics

| Metric | What it measures | Ground truth needed? |
|--------|-----------------|----------------------|
| `faithfulness` | Answer factually consistent with context | No |
| `answer_relevancy` | Answer addresses the question | No |
| `context_precision` | Retrieved context is relevant (low noise) | Yes |
| `context_recall` | Retrieved context covers the ground truth | Yes |

All scores: 0 to 1 (higher = better). Target >= 0.8 for production.

## Quickstart

### Run RAGAS evaluation on sample data
```bash
python src/ragas_evaluator.py
```

### Run RAG pipeline with LangSmith tracing
```bash
python src/rag_pipeline.py
```

### Run full LangSmith experiment (RAGAS scores logged to LangSmith)
```bash
python src/langsmith_logger.py
```

### Use notebooks (recommended for learning)
```
01 → RAGAS basics and metrics
02 → Build a RAG pipeline + evaluate it
03 → LangSmith tracing, datasets, experiments
```

## What You'll Learn

- How to evaluate any RAG pipeline without human-labeled data
- How to identify whether the retriever or the LLM is causing quality issues
- How to trace LLM calls with LangSmith for debugging
- How to run and compare experiments in LangSmith UI
- How RAGAS + LangSmith work together end-to-end
