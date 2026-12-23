"""Оценка RAG-ассистента через эксперименты RAGAS и OpenAI."""

import asyncio
import sys
from collections.abc import Awaitable
from math import isfinite
from statistics import mean

from openai import AsyncOpenAI
from pydantic import BaseModel
from ragas import Dataset, Experiment, experiment
from ragas.backends.inmemory import InMemoryBackend
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    Faithfulness,
)
from ragas.metrics.result import MetricResult

import config
from rag_pipeline import RAGPipeline


EVALUATION_CASES = [
    (
        "Что такое машинное обучение?",
        "Машинное обучение — раздел искусственного интеллекта, который позволяет "
        "компьютерам обучаться на данных без явного программирования.",
    ),
    (
        "Какие основные типы машинного обучения существуют?",
        "Основные типы — обучение с учителем, обучение без учителя и обучение с подкреплением.",
    ),
    (
        "Что такое нейронная сеть?",
        "Нейронная сеть — модель из слоёв взаимосвязанных нейронов, которые обрабатывают информацию.",
    ),
    (
        "Как работают трансформеры в NLP?",
        "Трансформеры обрабатывают последовательности текста с помощью механизма самовнимания.",
    ),
    (
        "Что такое RAG и как он работает?",
        "RAG сочетает извлечение и генерацию: система находит релевантные документы в базе "
        "знаний и передаёт их языковой модели как контекст для генерации ответа.",
    ),
]


class EvaluationSample(BaseModel):
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str


class EvaluationResult(EvaluationSample):
    faithfulness: float | None
    context_precision: float | None
    answer_relevancy: float | None


def prepare_dataset(
    pipeline: RAGPipeline, cases: list[tuple[str, str]]
) -> Dataset[EvaluationSample]:
    dataset = Dataset("rag_assistant", InMemoryBackend(), data_model=EvaluationSample)
    print("[*] Получение ответов от RAG системы...")
    for question, reference in cases:
        result = pipeline.query(question, use_cache=False)
        dataset.append(
            EvaluationSample(
                user_input=question,
                response=result["answer"],
                retrieved_contexts=[doc["text"] for doc in result["context_docs"]],
                reference=reference,
            )
        )
    return dataset


async def metric_value(
    name: str, question: str, scoring: Awaitable[MetricResult]
) -> float | None:
    try:
        value = (await scoring).value
    except Exception as error:
        print(f"[!] {name}, вопрос «{question}»: {error}", file=sys.stderr)
        return None
    return value if isfinite(value) else None


@experiment(EvaluationResult, name_prefix="rag-assistant")
async def evaluate_sample(
    row: EvaluationSample,
    faithfulness: Faithfulness,
    context_precision: ContextPrecisionWithReference,
    answer_relevancy: AnswerRelevancy,
) -> EvaluationResult:
    faithfulness_score = await metric_value(
        "Faithfulness",
        row.user_input,
        faithfulness.ascore(
            user_input=row.user_input,
            response=row.response,
            retrieved_contexts=row.retrieved_contexts,
        ),
    )
    context_precision_score = await metric_value(
        "Context Precision",
        row.user_input,
        context_precision.ascore(
            user_input=row.user_input,
            reference=row.reference,
            retrieved_contexts=row.retrieved_contexts,
        ),
    )
    answer_relevancy_score = await metric_value(
        "Answer Relevancy",
        row.user_input,
        answer_relevancy.ascore(user_input=row.user_input, response=row.response),
    )
    return EvaluationResult(
        **row.model_dump(),
        faithfulness=faithfulness_score,
        context_precision=context_precision_score,
        answer_relevancy=answer_relevancy_score,
    )


async def run_experiment(dataset: Dataset[EvaluationSample], model: str) -> Experiment:
    async with AsyncOpenAI(api_key=config.OPENAI_API_KEY) as client:
        llm = llm_factory(model, client=client)
        embeddings = embedding_factory(
            "openai", model=config.OPENAI_EMBEDDING_MODEL, client=client
        )
        return await evaluate_sample.arun(
            dataset,
            faithfulness=Faithfulness(llm=llm),
            context_precision=ContextPrecisionWithReference(llm=llm),
            answer_relevancy=AnswerRelevancy(llm=llm, embeddings=embeddings),
        )


def format_score(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "не удалось вычислить"


def print_results(dataset: Dataset[EvaluationSample], result: Experiment) -> None:
    # Эксперимент возвращает строки в порядке завершения задач.
    results_by_question = {row.user_input: row for row in result}
    metrics = (
        ("faithfulness", "Faithfulness"),
        ("context_precision", "Context Precision"),
        ("answer_relevancy", "Answer Relevancy"),
    )

    print(f"\nРЕЗУЛЬТАТЫ ОЦЕНКИ — {result.name}")
    averages = []
    for field, label in metrics:
        values = [value for row in result if (value := getattr(row, field)) is not None]
        average = mean(values) if values else None
        print(f"   {label}: {format_score(average)} ({len(values)}/{len(dataset)})")
        if average is not None:
            averages.append(average)

    if len(averages) == len(metrics):
        avg_score = mean(averages)
        print(f"\n[ИТОГО] Средний балл: {avg_score:.4f}")
        if avg_score >= 0.7:
            print("   Оценка: Отличное качество [OK]")
        elif avg_score >= 0.5:
            print("   Оценка: Удовлетворительное качество [!]")
        else:
            print("   Оценка: Требует значительного улучшения [X]")

    print("\nДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ ПО ВОПРОСАМ")
    for index, sample in enumerate(dataset, 1):
        print(f"\n{index}. {sample.user_input}")
        row = results_by_question.get(sample.user_input)
        for field, label in metrics:
            print(f"   {label}: {format_score(getattr(row, field, None))}")

    if not averages:
        raise RuntimeError("Ни одна метрика не была рассчитана")


def evaluate_rag_system() -> None:
    print("ОЦЕНКА КАЧЕСТВА RAG-СИСТЕМЫ ЧЕРЕЗ RAGAS\n")

    if not config.OPENAI_API_KEY:
        sys.exit("[ОШИБКА] Задайте OPENAI_API_KEY в окружении или в файле .env")
    if not config.OPENAI_MODEL:
        sys.exit("[ОШИБКА] Задайте OPENAI_MODEL в окружении или в файле .env")

    try:
        pipeline = RAGPipeline(
            collection_name="api_rag_collection",
            cache_db_path="api_rag_cache.db",
            data_file="data/docs.txt",
        )
        dataset = prepare_dataset(pipeline, EVALUATION_CASES)
        print("\n[*] Запуск эксперимента RAGAS...")
        print("   Метрики: Faithfulness, Context Precision, Answer Relevancy")
        result = asyncio.run(run_experiment(dataset, config.OPENAI_MODEL))
        print_results(dataset, result)
    except Exception as error:
        sys.exit(f"[ОШИБКА] Ошибка при оценке: {error}")

    print("\n[OK] Оценка завершена!")


if __name__ == "__main__":
    evaluate_rag_system()
