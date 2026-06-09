import json
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

ALL_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def load_sample_data(path: str = "data/sample_qa.json") -> Dataset:
    with open(path, "r") as f:
        records = json.load(f)
    return Dataset.from_list(records)


def run_ragas_eval(dataset: Dataset, metrics: list = None) -> dict:
    if metrics is None:
        metrics = ALL_METRICS

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings()

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
    )
    return result


def print_scores(result: dict):
    print("\n===== RAGAS Evaluation Scores =====")
    for metric, score in result.items():
        print(f"  {metric:<25} : {score:.4f}")
    print("====================================\n")


if __name__ == "__main__":
    dataset = load_sample_data()
    print(f"Loaded {len(dataset)} evaluation samples.")

    result = run_ragas_eval(dataset)
    print_scores(result)

    df = result.to_pandas()
    df.to_csv("data/ragas_results.csv", index=False)
    print("Results saved to data/ragas_results.csv")
