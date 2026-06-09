from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable

load_dotenv()

DOCUMENTS = [
    "Retrieval-Augmented Generation (RAG) is a framework that combines a retrieval system with a language model.",
    "RAGAS (Retrieval Augmented Generation Assessment) is an open-source framework for evaluating RAG pipelines.",
    "LangSmith is a developer platform by LangChain for tracing, evaluating, and monitoring LLM applications.",
    "Faithfulness in RAGAS measures factual consistency of the generated answer with respect to retrieved context.",
    "Context recall evaluates whether the retrieved documents contain all information needed to answer correctly.",
    "Context precision measures the signal-to-noise ratio of retrieved contexts — how relevant they are.",
    "Answer relevancy in RAGAS measures how well the generated answer addresses the original question.",
    "LangSmith enables developers to trace every LLM call and chain step for debugging and monitoring.",
    "RAGAS supports synthetic test set generation using TestsetGenerator to create evaluation datasets automatically.",
    "LangSmith experiments allow comparing multiple runs of a pipeline to find the best configuration.",
]


def build_vectorstore() -> FAISS:
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    docs = [Document(page_content=t) for t in DOCUMENTS]
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings()
    return FAISS.from_documents(chunks, embeddings)


def build_rag_chain(vectorstore: FAISS):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        """Answer the question using only the context below. Be concise.

Context:
{context}

Question: {question}
Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


@traceable(name="rag_answer")
def get_answer(question: str, chain, retriever) -> dict:
    answer = chain.invoke(question)
    contexts = [d.page_content for d in retriever.invoke(question)]
    return {"question": question, "answer": answer, "contexts": contexts}


if __name__ == "__main__":
    vectorstore = build_vectorstore()
    chain, retriever = build_rag_chain(vectorstore)

    questions = [
        "What is RAG?",
        "What metrics does RAGAS provide?",
        "What is LangSmith used for?",
    ]

    for q in questions:
        result = get_answer(q, chain, retriever)
        print(f"Q: {result['question']}")
        print(f"A: {result['answer']}")
        print(f"Contexts used: {len(result['contexts'])}\n")
