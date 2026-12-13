
from langchain_openai import ChatOpenAI

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_core.chat_history import InMemoryChatMessageHistory
import os
from dotenv import load_dotenv
openai_key = os.getenv('OPENAI_API_KEY')

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=openai_key,
    temperature=0.5
)


# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])


# Chain
chain = prompt | llm | StrOutputParser()


# Store conversation history
store = {}


def get_session_history(session_id: str):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# Add message history functionality
chatbot = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)


# Chat
while True:

    user_question = input("Enter question: ")

    if user_question.lower() == "exit":
        break

    response = chatbot.invoke(
        {"question": user_question},
        config={
            "configurable": {
                "session_id": "user_123"
            }
        }
    )

    print("AI:", response)
