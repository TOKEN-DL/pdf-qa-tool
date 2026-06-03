from langchain_deepseek import ChatDeepSeek
from langchain_classic.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_deepseek import ChatDeepSeek
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
from langchain_classic.memory import ConversationBufferMemory
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader



def qa_agent(api_key,embedding_key, memory, uploaded_file, question):
    # 模型设置
    model = ChatDeepSeek(model="deepseek-chat", api_key=api_key)
    # 上传文件处理
    # 1.读取文件二进制信息
    file_content = uploaded_file.read()
    # 2.设置本地文件路径
    temp_file_path = "temp.pdf"
    # 3.创建文件并把文件信息写入
    with open(temp_file_path, "wb") as temp_file:
        temp_file.write(file_content)

    # 数据载入向量数据库阶段
    # 1.读取数据
    loader = PyPDFLoader(temp_file_path)
    docs = loader.load()
    # 2.文本分割
    # 设置文本分割器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  # 每块文本最大长度
        chunk_overlap=40,  # 分割片段之间重叠的长度
        separators=["\n\n", "\n", "。", "!", "?", ",", "、", ""]  # 用于分割的字符

    )
    # 进行分割
    texts = text_splitter.split_documents(docs)
    # 3.文档内容向量化
    # 设置向量化模型
    embedding = DashScopeEmbeddings(
        model="text-embedding-v4",  # 指定阿里向量模型
        dashscope_api_key=embedding_key
    )
    # 设置向量数据库, 传入数据
    db = FAISS.from_documents(texts, embedding)

    # 检索数据库
    retriever = db.as_retriever()

    # 使用官方定义的记忆检索工作流
    qa = ConversationalRetrievalChain.from_llm(
       llm=model, retriever=retriever, memory=memory
    )

    result = qa.invoke({"chat_history":memory, "question":question})  # ConversationalRetrievalChain的返回值有，是一个对象，里面字段有chat_history, answer
    return result






