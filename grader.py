from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()


@lru_cache(maxsize=1)
def get_grader_chain():
    llm = ChatOpenAI(
        model=os.getenv("GRADER_MODEL", "gpt-4o-mini"),
        temperature=0,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                'You are a strict binary relevance grader. Output only "yes" or '
                '"no" with no explanation.',
            ),
            (
                "human",
                "Question:\n{question}\n\nDocument:\n{document}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()
