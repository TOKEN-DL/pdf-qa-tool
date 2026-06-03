import streamlit as st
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

from utils import qa_agent

st.title("AI智能PDF问答工具")

with st.sidebar:
    api_key = st.text_input("请输入DeepSeek Key：", type="password")
    embedding_key = st.text_input("请输入阿里Embedding Key：", type="password")

# 记忆设置
if "memory" not in  st.session_state:
    st.session_state["memory"] = ConversationBufferMemory(
        return_messages = True,
        memory_key="chat_history",
        output_key="answer"
    )

uploaded_file = st.file_uploader("上传你的PDF文件", type="pdf")

question = st.text_input("对PDF内容进行提问", disabled=not uploaded_file)

# 对输入的数据进行检查
if uploaded_file and question and not api_key and not embedding_key:
    st.info("请输入你的Deepseek_key")

if uploaded_file and question and api_key and not embedding_key:
    st.info("请输入你的Embedding_key")
if uploaded_file and question and api_key and embedding_key:
    with st.spinner("AI在思考中，请等待"):
        response = qa_agent(api_key, embedding_key,
                            st.session_state["memory"], uploaded_file, question)
        st.write("###答案")
        st.write(response["answer"])
        st.session_state["chat_history"] = response["chat_history"]


# 历史消息处理， 打印用户消息和AI消息
if "chat_history" in st.session_state:
    with st.expander("历史消息"):
        for i in range(0, len(st.session_state["chat_history"]), 2):
            human_message = st.session_state["chat_history"][i]
            ai_message = st.session_state["chat_history"][i + 1]
            st.write(human_message.content)
            st.write(ai_message.content)
            if i < len(st.session_state["chat_history"]) - 2:
                st.divider()
