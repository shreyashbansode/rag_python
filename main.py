from langchain_openai import ChatOpenAI
import os
from langchain_core.messages import  SystemMessage,HumanMessage ,AIMessage
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda , RunnablePassthrough
from dotenv import load_dotenv
load_dotenv()


openai_key = os.getenv('OPENAI_API_KEY')


llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=openai_key,
    temperature=0.5
)


promt = ChatPromptTemplate.from_messages(
    [
        ("system","Your are a experienced software developer"),
        MessagesPlaceholder(variable_name='history'),
        ("human","{question}")
    ]
)

parser = StrOutputParser()

def get_answer(data):
    return data["answer"]



def count_words (text):
    return {
        "answer":text,
        "word_count":len(text.split())
    }


word_counter = RunnableLambda(count_words)

chain =RunnablePassthrough()| promt | llm |parser |word_counter


chat_history =[]

while True:
    user_question = input('Enter your question : ')

    if user_question.lower().strip() == "exit":
        print("Chat ended!")
        break
    response =chain.invoke({
    "question":user_question,
    "history":chat_history
})
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=response['answer']))
    print(chat_history) 



