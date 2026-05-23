# %%
"""
# Тема 07 — RAG-система для аналізу фінансових звітів

Система відповідає на питання про фінансові показники українських компаній,
використовуючи векторне сховище та LLM.

**Стек:** RecursiveCharacterTextSplitter (розбиття по компаніях) → локальні
embeddings (`sentence-transformers`, мультимовна модель) → Chroma → retriever
(k=2) → LLM `openai/gpt-4o-mini` через OpenRouter.

Embeddings рахуються локально, бо OpenRouter не надає ендпойнт `/embeddings`
(завдання дозволяє альтернативні інструменти зі збереженням RAG-логіки).
"""

# %%
# !pip install langchain langchain-openai langchain-community langchain-chroma langchain-huggingface chromadb tiktoken
import os
import getpass

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-4o-mini"
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "finansovi_zvity_kompaniy"

api_key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter API key: ")

# %%
"""
## Підготовка даних

Кожна компанія — окремий абзац (розділені порожнім рядком). Розбиваємо текст по
абзацах, отримуючи рівно 4 чанки — по одному на компанію.
"""

# %%
financial_data = """ТехНова Інк за 2024 рік: виручка 450 млн дол (+18 відсотків), чистий прибуток 67 млн дол, маржа EBITDA 22 відсотки.
Працівників 2300 осіб. ROE становить 15.2 відсотка. Співвідношення борг до EBITDA дорівнює 1.8. Штаб-квартира у Львові.

ГрінЕнерджі Солюшнс за 2024 рік: виручка 890 млн дол (+35 відсотків), чистий прибуток 156 млн дол, маржа EBITDA 28 відсотків.
Працівників 5100 осіб. ROE становить 19.7 відсотка. Співвідношення борг до EBITDA дорівнює 0.9. Лідер у секторі відновлюваної енергії.

РітейлМакс Груп за 2024 рік: виручка 1200 млн дол (+8 відсотків), чистий прибуток 48 млн дол, маржа EBITDA 12 відсотків.
Працівників 8500 осіб. ROE становить 9.3 відсотка. Співвідношення борг до EBITDA дорівнює 3.2. Мережа з 340 магазинів в Україні.

ФінТех Дайнамікс за 2024 рік: виручка 230 млн дол (+52 відсотки), чистий збиток мінус 15 млн дол, маржа EBITDA мінус 8 відсотків.
Працівників 890 осіб. Від'ємний показник ROE. Стартап який активно інвестує у масштабування бізнесу."""

companies = [c.strip() for c in financial_data.strip().split("\n\n")]
chunk_size = max(len(c) for c in companies) + 1

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n"], chunk_size=chunk_size, chunk_overlap=0, keep_separator=False
)
chunks = splitter.create_documents([financial_data.strip()])
for doc in chunks:
    doc.metadata["company"] = doc.page_content.split(" за 2024")[0].strip()

assert len(chunks) == 4, f"Очікувалось 4 чанки, отримано {len(chunks)}"

print(f"Кількість чанків: {len(chunks)}")
for i, doc in enumerate(chunks, 1):
    print(f"\n[Чанк {i}] компанія: {doc.metadata['company']}")
    print(doc.page_content)

# %%
"""
## Основний код — RAG

Будуємо векторне сховище Chroma з осмисленою назвою колекції, налаштовуємо
retriever на 2 документи (k=2) і збираємо RAG-ланцюг з LLM через OpenRouter.
"""

# %%
embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    collection_metadata={"description": "Фінансові звіти українських компаній за 2024 рік"},
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

llm = ChatOpenAI(model=LLM_MODEL, base_url=BASE_URL, api_key=api_key, temperature=0)

prompt = ChatPromptTemplate.from_template(
    """Ти фінансовий аналітик. Відповідай українською мовою, стисло й точно,
спираючись ВИКЛЮЧНО на наведений контекст. Якщо у контексті немає інформації
для відповіді — напиши, що інформація відсутня.

Контекст:
{context}

Питання: {question}
Відповідь:"""
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


def ask(question):
    """Повертає відповідь RAG-системи на запитання."""
    return rag_chain.invoke(question).strip()


# %%
"""
## Візуалізація

Порівняння ключових фінансових показників компаній за 2024 рік.
"""

# %%
metrics = pd.DataFrame(
    {
        "Компанія": ["ТехНова", "ГрінЕнерджі", "РітейлМакс", "ФінТех"],
        "Виручка, млн дол": [450, 890, 1200, 230],
        "Чистий прибуток, млн дол": [67, 156, 48, -15],
        "Маржа EBITDA, %": [22, 28, 12, -8],
        "ROE, %": [15.2, 19.7, 9.3, np.nan],
        "Працівників": [2300, 5100, 8500, 890],
    }
)
print(metrics.to_string(index=False))

plot_cols = ["Виручка, млн дол", "Чистий прибуток, млн дол", "Маржа EBITDA, %", "Працівників"]
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.flat, plot_cols):
    sns.barplot(data=metrics, x="Компанія", y=col, hue="Компанія", legend=False, ax=ax)
    ax.set_title(col)
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f")
fig.suptitle("Фінансові показники компаній за 2024 рік", fontsize=14)
fig.tight_layout()
plt.show()

# %%
"""
## Висновки — тестові питання

Шість контрольних питань. Шосте — про неіснуючу компанію (ЕкоПакування Солюшнс).
"""

# %%
questions = [
    "Яка виручка у компанії ТехНова Інк за 2024 рік?",
    "Скільки працівників у ГрінЕнерджі Солюшнс?",
    "Який показник ROE у РітейлМакс Груп?",
    "Де знаходиться штаб-квартира ТехНова Інк?",
    "Яка маржа EBITDA у ФінТех Дайнамікс?",
    "Який чистий прибуток у ЕкоПакування Солюшнс?",
]

print("=" * 70)
for i, q in enumerate(questions, 1):
    print(f"Питання {i}: {q}")
    print(f"Відповідь: {ask(q)}")
    print("-" * 70)

# %%
"""
## Підсумок

- Текст розбито на **4 логічні чанки** (по одному на компанію) за допомогою
  `RecursiveCharacterTextSplitter` (separator `\n\n`).
- Векторне сховище **Chroma**, колекція `finansovi_zvity_kompaniy`, retriever **k=2**.
- Питання 1–5 отримують точні відповіді з конкретними цифрами.
- Питання 6 (неіснуюча компанія) — система повідомляє, що інформація відсутня.
"""
