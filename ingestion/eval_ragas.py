import os
import requests
from dotenv import load_dotenv
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithoutReference,
    LLMContextRecall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from config import DATA_DIR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env.local"))
load_dotenv(os.path.abspath(os.path.join(BASE_DIR, "..", "gateway", ".env.local")))

evaluator_llm = LangchainLLMWrapper(
    ChatGroq(model="openai/gpt-oss-20b", api_key=os.environ["GROQ_API_KEY"], temperature=0)
)
evaluator_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
)

GOLDEN_DATASET = [
    {
        "question": "How do I connect and set up the WNR854T wireless router?",
        "role": "employee",
        "reference": "Connect the modem to the router Internet port, connect your computer, power on the devices, and run the setup wizard."
    },
    {
        "question": "What is Infinite Context in AI models?",
        "role": "employee",
        "reference": "Infinite context refers to methods enabling language models to process arbitrarily long input sequences without losing prior context."
    },
    {
        "question": "Show 5 sample records from superstore_sales.",
        "role": "admin",
        "reference": "The superstore_sales table contains retail order records including order ID, customer, region, category, and sales."
    },
]

samples = []
for item in GOLDEN_DATASET:
    res = requests.post(
        "http://127.0.0.1:8000/chat",
        json={"prompt": item["question"], "role": item["role"]},
    ).json()

    samples.append(
        SingleTurnSample(
            user_input=item["question"],
            retrieved_contexts=res.get("contexts", []),
            response=res.get("answer", ""),
            reference=item["reference"],
        )
    )

eval_dataset = EvaluationDataset(samples=samples)

results = evaluate(
    dataset=eval_dataset,
    metrics=[
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        LLMContextPrecisionWithoutReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ],
)

df = results.to_pandas()
print(df[["user_input", "faithfulness", "answer_relevancy", "context_recall"]])
report_path = os.path.join(DATA_DIR, "ragas_eval_report.csv")
df.to_csv(report_path, index=False)
print(f"Saved Ragas evaluation report to {report_path}")