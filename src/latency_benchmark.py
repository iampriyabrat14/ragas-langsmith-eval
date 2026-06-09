import time
import numpy as np
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DOCUMENTS = [
    "RAG combines retrieval with generation to produce grounded, accurate answers.",
    "RAGAS evaluates RAG pipelines using faithfulness, answer relevancy, context precision, and context recall.",
    "LangSmith provides full tracing of every LLM call, chain, and tool use for debugging.",
    "TestsetGenerator in RAGAS creates synthetic QA datasets from your documents.",
    "LangSmith experiments allow comparing multiple pipeline runs side by side.",
]

QUESTIONS = [
    "What is RAG?",
    "What metrics does RAGAS provide?",
    "What is LangSmith used for?",
    "How does RAGAS evaluate context quality?",
    "What is faithfulness in RAGAS?",
    "How do you create a test dataset with RAGAS?",
    "What is context recall?",
    "How does LangSmith help with debugging?",
    "What is context precision?",
    "How do LangSmith experiments work?",
]


def build_chain():
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(
        [Document(page_content=d) for d in DOCUMENTS], embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(
        "Answer using only the context below.\n\nContext:\n{context}\n\nQ: {question}\nA:"
    )
    chain = (
        {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)),
         "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return chain


def measure_latency(chain, questions: list, runs: int = 3) -> list[float]:
    latencies = []
    total = len(questions) * runs
    print(f"Running {total} requests ({len(questions)} questions x {runs} runs)...\n")

    for run in range(runs):
        for q in questions:
            start = time.perf_counter()
            chain.invoke(q)
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)
            print(f"  [{run+1}/{runs}] {q[:45]:<45} -> {elapsed_ms:.0f}ms")

    return latencies


def print_latency_report(latencies: list[float]):
    arr = np.array(latencies)
    print("\n" + "="*45)
    print("       LATENCY REPORT (milliseconds)")
    print("="*45)
    print(f"  Total requests : {len(arr)}")
    print(f"  Min            : {arr.min():.0f} ms")
    print(f"  p50 (median)   : {np.percentile(arr, 50):.0f} ms")
    print(f"  p75            : {np.percentile(arr, 75):.0f} ms")
    print(f"  p90            : {np.percentile(arr, 90):.0f} ms")
    print(f"  p95            : {np.percentile(arr, 95):.0f} ms")
    print(f"  p99            : {np.percentile(arr, 99):.0f} ms")
    print(f"  Max            : {arr.max():.0f} ms")
    print(f"  Mean           : {arr.mean():.0f} ms")
    print("="*45)

    # flag slow requests
    p95 = np.percentile(arr, 95)
    slow = [(i+1, v) for i, v in enumerate(latencies) if v > p95]
    if slow:
        print(f"\n  Requests above p95 ({p95:.0f}ms):")
        for idx, val in slow:
            print(f"    Request #{idx}: {val:.0f}ms")


if __name__ == "__main__":
    print("Building RAG chain...")
    chain = build_chain()

    latencies = measure_latency(chain, QUESTIONS, runs=3)
    print_latency_report(latencies)
