# -*- coding: utf-8 -*-

import os
from langchain_community.chat_models import ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain


def main():
    """
    一个完整的 RAG (Retrieval-Augmented Generation) 示例
    """
    # 1. 初始化大语言模型 (LLM) 和嵌入模型 (Embedding Model)
    # 确保你的 Ollama 服务正在运行，并且已经下载了 deepseek-r1:1.5b 模型
    llm = ChatOllama(model="deepseek-r1:1.5b")
    
    # 注意：虽然这里为了演示方便使用了同一个模型，但在实际生产中，
    # 建议使用专门的 Embedding 模型（如 `ollama pull nomic-embed-text`），效果会好很多。
    embeddings = OllamaEmbeddings(model="deepseek-r1:1.5b")

    # 2. 准备我们的知识库 (一些示例文档)
    # 加载本地的 txt 文件
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, "my_knowledge.txt")
    try:
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
    except Exception:
        print("UTF-8 读取失败，尝试使用系统默认编码读取...")
        loader = TextLoader(file_path)
        docs = loader.load()

    # 3. 文本分割 (Split)
    # 将文档分割成更小的块，以便进行有效的嵌入和检索
    # chunk_size=500: 每个块约500字符，适合问答
    # chunk_overlap=50: 块之间重叠50字符，防止关键信息被切断
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    documents = text_splitter.split_documents(docs)

    # 4. 嵌入并存入向量数据库 (Embed & Store)
    # 使用 FAISS 在内存中创建一个向量数据库
    print("正在创建向量数据库...")
    vector_store = FAISS.from_documents(documents, embeddings)
    print("向量数据库创建完成！")

    # 5. 定义一个 Prompt 模板
    # 这个模板指导 LLM 如何利用检索到的上下文来回答问题
    prompt = ChatPromptTemplate.from_template("""
    你是一个智能助手。请严格根据以下提供的<context>上下文内容来回答问题。
    如果上下文中没有答案，请直接回答“我根据提供的资料无法回答这个问题”，不要编造。

    <context>
    {context}
    </context>

    问题: {input}
    """)

    # 6. 创建一个文档处理链 (Stuff Documents Chain)
    # 它负责将检索到的文档“塞入”到 Prompt 中
    document_chain = create_stuff_documents_chain(llm, prompt)

    # 7. 创建一个检索器 (Retriever)
    # 它负责从向量数据库中根据问题检索相关文档
    retriever = vector_store.as_retriever()

    # 8. 创建完整的检索链 (Retrieval Chain)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    # 9. 调用链并提问
    question = "谁是反重力滑板竞速的冠军？你从哪里知道的？"
    response = retrieval_chain.invoke({"input": question})
    print(f"\n问题: {question}")
    print(f"回答: {response['answer']}")
    
    # 增加：打印参考来源，用于调试和验证
    print("\n--- 参考文档来源 ---")
    for i, doc in enumerate(response.get("context", [])):
        print(f"[来源 {i+1}] {doc.page_content[:50].replace(chr(10), ' ')}...")

if __name__ == "__main__":
    main()