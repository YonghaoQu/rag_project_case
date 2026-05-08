import config_data as config
from file_history_store import get_history
from vector_stores import VectorStoreService

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser


def print_prompt(prompt):
    sep = "=" * 20
    print(sep, prompt.to_string(), sep, sep="\n")
    return prompt


class RagService(object):
    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embeddings_model_name),
        )
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "以我提供的已知参考资料为主，简洁和专业的回答用户问题，参考资料：{context}",
                ),
                ("system", "并且我提供用户的对话历史记录如下："),
                MessagesPlaceholder(variable_name="history"),
                ("human", "请回答用户提问{input}"),
            ]
        )
        self.chat_model = ChatTongyi(model=config.chat_model_name)
        self.chain = self.__get_chain()

    def __get_chain(self):
        retriever = self.vector_service.get_retriever()

        def format_documents(docs):
            if not docs:
                return "无相关参考资料"

            formatted = "\n".join(
                f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}"
                for doc in docs
            )
            return f"[\n{formatted}\n]"

        from operator import itemgetter

        chain = (
            {
                "input": itemgetter("input"),
                "context": itemgetter("input") | retriever | format_documents,
                "history": itemgetter("history"),
            }
            | self.prompt_template
            | print_prompt
            | self.chat_model
            | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain


session_config = {
    "configurable": {
        "session_id": "user_001",
    }
}
res = RagService().chain.invoke({"input": "我的身高170厘米，尺码推荐"}, session_config)
print(res)
