from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=1.2
)

model = ChatHuggingFace(llm=llm)

video_id = "GpQSUjNsNm0"
try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id)
    transcript = " ".join(chunk.text for chunk in transcript_list)

except TranscriptsDisabled:
    print("Transcripts are disabled for this video.")


#SPLITTING THE TRANSCRIPT INTO CHUNKS
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])

#VECTORIZE THE CHUNKS
vectorstore = FAISS.from_documents(chunks, embeddings)

#RETRIVAL

retriever = vectorstore.as_retriever(search_type="similarity",search_kwargs={"k": 4})

#question
#retriever.invoke("")

#AUGMENTATION
prommpt = PromptTemplate(
    template="""
    You are a helpful assistant.
    Answer only from the provided transcript context.
    if the context is insufficient, just say "I don't know".

    {context}

    Question: {question}
""",
    input_variables=["context", "question"],
)

question = "can you summarize the video"
retrieved_doc = retriever.invoke(question)

context_text = "\n\n".join(doc.page_content for doc in retrieved_doc)
final_prompt = prommpt.invoke({"context":context_text, "question":question})

#GENERATION

answer = model.invoke(final_prompt)

print(answer.content)


#we can do this with help of chain and a parallel chain

# (question+context) -> prompt -> model -> parser

#improvements
#1 UI based
#2 evaluation -> langsmith, ragas
#3 indexing
#4 retrieval -> query rewriting with llm, MMR, reranking
