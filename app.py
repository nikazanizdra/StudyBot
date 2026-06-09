import streamlit as st
import uuid
import json
import os

os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from agent import graph

gemini = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="StudyBot",
    page_icon="📚",
    layout="wide"
)


# =========================
# CSS
# =========================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .stChatMessage {
        border-radius: 12px;
    }

    .stButton button {
        width: 100%;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# SESSION STATE
# =========================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "notes" not in st.session_state:
    st.session_state.notes = []

if "study_plan" not in st.session_state:
    st.session_state.study_plan = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = (
        "Ти корисний навчальний асистент."
    )


# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.title("📚 StudyBot")

    mode = st.radio(
        "Режим роботи",
        [
            "Агент",
            "Звичайний чат"
        ]
    )

    temperature = st.slider(
        "Temperature",
        0.0,
        1.0,
        0.3,
        0.1
    )

    max_tokens = st.slider(
        "Max tokens",
        100,
        4000,
        1000
    )

    st.subheader("System Prompt")

    st.session_state.system_prompt = st.text_area(
        "",
        value=st.session_state.system_prompt,
        height=150
    )

    st.divider()

    st.subheader("📊 Мій прогрес")

    completed = len(
        [
            n
            for n in st.session_state.notes
            if "✅" in n
        ]
    )

    total = max(
        len(st.session_state.notes),
        1
    )

    progress = completed / total

    st.progress(progress)

    st.metric(
        "Вивчено тем",
        completed
    )

    st.metric(
        "Всього нотаток",
        len(st.session_state.notes)
    )

    st.metric(
        "Днів поспіль",
        1
    )

    st.divider()

    st.subheader("Статистика")

    msg_count = len(
        st.session_state.messages
    )

    token_estimate = sum(
        len(m["content"]) // 4
        for m in st.session_state.messages
    )

    st.metric(
        "Повідомлень",
        msg_count
    )

    st.metric(
        "≈ Токенів",
        token_estimate
    )

    st.divider()

    if st.button("🧹 Очистити історію"):

        st.session_state.messages = []

        st.session_state.thread_id = str(
            uuid.uuid4()
        )

        st.rerun()

    if st.button("📅 Новий план"):

        st.session_state.messages.append(
            {
                "role": "user",
                "content":
                "Склади план навчання на 7 днів"
            }
        )

    if st.button("📝 Показати нотатки"):

        st.session_state.messages.append(
            {
                "role": "user",
                "content":
                "Покажи всі мої нотатки"
            }
        )

    st.divider()

    export_data = json.dumps(
        st.session_state.messages,
        ensure_ascii=False,
        indent=2
    )

    st.download_button(
        "⬇️ Експорт чату",
        export_data,
        file_name="chat_history.json",
        mime="application/json"
    )

    st.info(
        "StudyBot на базі LangGraph + Gemini"
    )


# =========================
# TABS
# =========================

tab_chat, tab_notes, tab_plan = st.tabs(
    [
        "💬 Чат",
        "📝 Мої нотатки",
        "📅 План навчання"
    ]
)


# =========================
# CHAT TAB
# =========================

with tab_chat:

    if len(st.session_state.messages) == 0:

        st.chat_message("assistant").write(
            "Привіт! Я StudyBot 📚"
        )

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.write(msg["content"])

    prompt = st.chat_input(
    "Запитай про навчання..."
)

if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.write(prompt)

    config = {
        "configurable": {
            "thread_id":
            st.session_state.thread_id
        }
    }

    with st.spinner("Думаю..."):

        if mode == "Агент":

            result = graph.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content=prompt
                        )
                    ]
                },
                config=config
            )

            last_msg = result["messages"][-1]

            if isinstance(last_msg.content, list):

                answer = (
                    last_msg.content[0]["text"]
                )

            else:

                answer = str(
                    last_msg.content
                )

        else:

            response = gemini.invoke(
                st.session_state.system_prompt
                + "\n\n"
                + prompt
            )

            answer = response.content

    def stream_text(text):

        words = text.split()

        for word in words:

            yield word + " "

    with st.chat_message("assistant"):

        streamed = st.write_stream(
            stream_text(answer)
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": streamed
        }
    )

    if mode == "Агент":

        state = graph.get_state(config)

        if "notes" in state.values:

            st.session_state.notes = (
                state.values["notes"]
            )

    # Збереження плану навчання

    if "День 1:" in answer:

        plan = []

        lines = answer.split("\n")

        for line in lines:

            if line.startswith("День"):

                parts = line.split(":", 1)

                if len(parts) == 2:

                    plan.append(
                        {
                            "day": parts[0],
                            "topic": parts[1].strip()
                        }
                    )

        st.session_state.study_plan = plan


# =========================
# NOTES TAB
# =========================

with tab_notes:

    st.subheader(
        "📝 Мої навчальні нотатки"
    )

    if not st.session_state.notes:

        st.info(
            "Нотаток поки немає."
        )

    else:

        for i, note in enumerate(
            st.session_state.notes
        ):

            with st.expander(
                f"Нотатка {i+1}"
            ):

                st.write(note)

                if st.button(
                    "Видалити",
                    key=f"del_{i}"
                ):

                    st.session_state.notes.pop(i)

                    st.rerun()


# =========================
# PLAN TAB
# =========================

with tab_plan:

    st.subheader(
        "📅 План навчання"
    )

    if st.session_state.study_plan:

        for day in (
            st.session_state.study_plan
        ):

            col1, col2 = st.columns(
                [1, 4]
            )

            with col1:

                st.write(
                    f"**{day['day']}**"
                )

            with col2:

                st.write(
                    day["topic"]
                )

    else:

        st.info(
            "План ще не створено."
        )