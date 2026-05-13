# model_settings
chat_model_name = "qwen-flash"
embeddings_model_name = "text-embedding-v4"

# md5
md5_path = "./md5.txt"

# Chroma
collection_name = "rag"
persist_directory = "./chroma_db"

# langchain_text_spliters
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", " ", ""]
min_split_char_number = 1000

# retriever
similarity_threshold = 2

# user_id
session_config = {
    "configurable": {
        "session_id": "user_001",
    }
}
