from typing import Annotated, List
from typing_extensions import TypedDict

from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    ToolMessage
)

from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

from langchain_google_genai import ChatGoogleGenerativeAI

import wikipedia


def add_notes(prev: List[str], new: List[str]) -> List[str]:
    return (prev or []) + (new or [])


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    notes: Annotated[list[str], add_notes]


@tool
def add_note(text: str) -> str:
    """Додає нову нотатку."""
    return f"Нотатку додано: {text}"

@tool
def list_notes(notes: list[str]) -> str:
    """Показує всі нотатки."""

    if not notes:
        return "Нотаток поки немає."

    return "\n".join(notes)

@tool
def study_plan(topic: str, days: int) -> str:
    """Створює план навчання."""

    if days <= 0:
        return "Кількість днів повинна бути більшою за 0."

    subtopics = [
        "Вступ",
        "Основні поняття",
        "Практика",
        "Типові задачі",
        "Поглиблення",
        "Повторення",
        "Підсумок"
    ]

    result = []

    for i in range(days):
        result.append(
            f"День {i+1}: {subtopics[i % len(subtopics)]} ({topic})"
        )

    return "\n".join(result)


@tool
def wiki_search(topic: str) -> str:
    """Пошук інформації у Wikipedia."""

    try:
        wikipedia.set_lang("uk")

        return wikipedia.summary(
            topic,
            sentences=3
        )

    except wikipedia.exceptions.PageError:
        return "Сторінку не знайдено."

    except Exception as e:
        return str(e)


tools = [
    add_note,
    list_notes,
    study_plan,
    wiki_search
]


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

llm_with_tools = llm.bind_tools(tools)


def agent_node(state: AgentState):

    notes_text = (
        "\n".join(state["notes"])
        if state["notes"]
        else "Нотаток немає."
    )

    system_prompt = f"""
Ти StudyBot — навчальний асистент.

Доступні інструменти:
- add_note
- study_plan
- wiki_search
- list_notes

Нотатки користувача:
{notes_text}

Правила:
- якщо треба зберегти інформацію → add_note
- якщо потрібен план навчання → study_plan
- якщо потрібно пояснення теми → wiki_search
- якщо користувач хоче побачити нотатки → list_notes
"""

    messages = [
        SystemMessage(content=system_prompt),
        *state["messages"]
    ]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


def notes_update_node(state: AgentState):

    new_notes = []

    last_message = state["messages"][-1]

    if isinstance(last_message, ToolMessage):

        if "Нотатку додано:" in last_message.content:

            note = (
                last_message.content
                .replace("Нотатку додано:", "")
                .strip()
            )

            new_notes.append(note)

    return {
        "notes": new_notes
    }


builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))
builder.add_node("notes_updater", notes_update_node)

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)

builder.add_edge("tools", "notes_updater")
builder.add_edge("notes_updater", "agent")

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)