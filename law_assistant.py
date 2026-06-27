import os
import tempfile
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
import pyttsx3
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
RECORD_SECONDS = int(os.getenv("RECORD_SECONDS", "20"))
SAMPLE_RATE = 16000

print("Loading speech model, please wait...")
whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)
voices = engine.getProperty("voices")
if voices:
    engine.setProperty("voice", voices[0].id)


def speak_text(text: str):
    emotional_prefix = "I hear your concern and I want to answer carefully."
    message = f"{emotional_prefix}\n{text}"
    engine.say(message)
    engine.runAndWait()


def record_question(duration: int = RECORD_SECONDS, sample_rate: int = SAMPLE_RATE) -> str:
    print("\n🎙️  Voice mode enabled. Please speak your legal question clearly.")
    print(f"Recording for up to {duration} seconds...")
    sd.default.samplerate = sample_rate
    sd.default.channels = 1
    recording = sd.rec(int(duration * sample_rate), dtype="int16")
    sd.wait()
    print("Recording complete. Transcribing...")

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(tmp_file.name, sample_rate, recording)
    tmp_file.close()
    return tmp_file.name


def transcribe_audio(audio_path: str, language: str | None = None) -> str:
    segments, _ = whisper_model.transcribe(audio_path, language=language, task="transcribe")
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text


# Load the indexed law database
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectordb = Chroma(
    persist_directory="./law_db",
    embedding_function=embeddings
)

# Load the local LLM
llm = OllamaLLM(model="mistral")

# System prompt: makes it behave like a legal assistant
prompt_template = """You are an expert Indian legal assistant.
Use the following sections of Indian law to answer the question.
Always cite the specific Act and Section number in your answer.
If the answer is not in the provided context, say so clearly.

Legal Context:
{context}

Question: {question}

Legal Answer:"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# Build the RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectordb.as_retriever(search_kwargs={"k": 5}),
    chain_type_kwargs={"prompt": PROMPT},
    return_source_documents=True
)

print("Indian Law Voice Assistant is ready. Say 'quit' or 'exit' to stop.\n")
while True:
    try:
        audio_file = record_question()
        question = transcribe_audio(audio_file)
        os.remove(audio_file)
    except Exception as exc:
        print(f"Voice capture failed: {exc}")
        question = input("Please type your legal question instead: ").strip()

    if not question:
        print("I didn't catch that. Please try again.")
        continue

    print(f"\nYou asked: {question}\n")
    if question.lower().strip() in {"quit", "exit", "stop"}:
        print("Goodbye. Stay safe.")
        break

    result = qa_chain.invoke({"query": question})
    answer = result["result"].strip()

    formatted_answer = (
        "I understand your concern. Here is what I found:" + "\n\n" + answer
    )

    print("Answer:\n", formatted_answer)
    print("\nSources used:")
    for doc in result["source_documents"]:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        print(f"  - {source} p.{page}")
    print()

    try:
        speak_text(formatted_answer)
    except Exception as exc:
        print(f"Audio playback failed: {exc}")
        print("Answer spoken failed, but text output is available.")
