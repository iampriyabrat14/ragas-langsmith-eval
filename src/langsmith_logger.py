import os
import json
from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import evaluate as ls_evaluate
from langchain_openai import ChatOpenAI
from ragas import evaluate as ragas_evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset

load_dotenv()

client = Client()
PROJECT_NAME = os.getenv("LANGCHAIN_PROJECT", "ragas-langsmith-eval")


def create_langsmith_dataset(name: str, data_path: str = "data/sample_qa.json") -> str:
    with open(data_path, "r") as f:
        records = json.load(f)

    examples = [
        {
            "inputs": {"question": r["question"]},
            "outputs": {
                "answer": r["answer"],
                "contexts": r["contexts"],
                "ground_truth": r["ground_truth"],
            },
        }
        for r in records
    ]

    dataset = client.create_dataset(dataset_name=name, description="RAGAS eval dataset")
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created LangSmith dataset: '{name}' with {len(examples)} examples")
    return dataset.id


def ragas_evaluator_fn(run, example) -> dict:
    question = example.inputs["question"]
    answer = run.outputs.get("answer", "")
    contexts = run.outputs.get("contexts", [])
    ground_truth = example.outputs.get("ground_truth", "")

    dataset = Dataset.from_list([{
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth,
    }])

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    result = ragas_evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
    )

    scores = {}
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        val = result.get(metric)
        if val is not None:
            scores[metric] = float(val)
    return scores


def rag_target_fn(inputs: dict) -> dict:
    from src.rag_pipeline import build_vectorstore, build_rag_chain, get_answer
    vectorstore = build_vectorstore()
    chain, retriever = build_rag_chain(vectorstore)
    return get_answer(inputs["question"], chain, retriever)


def run_langsmith_experiment(dataset_name: str, experiment_prefix: str = "ragas-eval"):
    print(f"Running LangSmith experiment on dataset: '{dataset_name}'")
    results = ls_evaluate(
        rag_target_fn,
        data=dataset_name,
        evaluators=[ragas_evaluator_fn],
        experiment_prefix=experiment_prefix,
        metadata={"model": "gpt-4o-mini", "framework": "ragas"},
    )
    print(f"Experiment complete. View results in LangSmith under project: {PROJECT_NAME}")
    return results


if __name__ == "__main__":
    DATASET_NAME = "ragas-sample-dataset"

    existing = [d.name for d in client.list_datasets()]
    if DATASET_NAME not in existing:
        create_langsmith_dataset(DATASET_NAME)
    else:
        print(f"Dataset '{DATASET_NAME}' already exists, skipping creation.")

    run_langsmith_experiment(DATASET_NAME)
