import os
import tempfile
import asyncio
import json
from flask import Flask, request, jsonify, render_template, send_file, Response
import edge_tts
from gtts import gTTS
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from faster_whisper import WhisperModel

# Import the orchestrator
from orchestrator import VoxLegalOrchestrator

app = Flask(__name__)

# ── Language Configuration ──
LANGUAGES = {
    "en-IN": {"name": "English",    "voice": "en-IN-NeerjaNeural"},
    "hi-IN": {"name": "हिन्दी (Hindi)",     "voice": "hi-IN-SwaraNeural"},
    
    "ta-IN": {"name": "தமிழ் (Tamil)",     "voice": "ta-IN-PallaviNeural"},
    "te-IN": {"name": "తెలుగు (Telugu)",    "voice": "te-IN-ShrutiNeural"},
    "bn-IN": {"name": "বাংলা (Bengali)",    "voice": "bn-IN-TanishaaNeural"},
    "kn-IN": {"name": "ಕನ್ನಡ (Kannada)",    "voice": "kn-IN-SapnaNeural"},
    "ml-IN": {"name": "മലയാളം (Malayalam)", "voice": "ml-IN-SobhanaNeural"},
    "mr-IN": {"name": "मराठी (Marathi)",    "voice": "mr-IN-AarohiNeural"},
    "gu-IN": {"name": "ગુજરાતી (Gujarati)", "voice": "gu-IN-DhwaniNeural"},
    "pa-IN": {"name": "ਪੰਜਾਬੀ (Punjabi)",  "voice": "gtts"},
    "ur-IN": {"name": "اردو (Urdu)",  "voice": "ur-IN-GulNeural"},
    "hinglish-IN": {"name": "Hinglish", "voice": "hi-IN-SwaraNeural"},
}

LANGUAGE_NAMES = {
    "en-IN": "English", "hi-IN": "Hindi", "ta-IN": "Tamil",
    "te-IN": "Telugu",  "bn-IN": "Bengali", "kn-IN": "Kannada",
    "ml-IN": "Malayalam", "mr-IN": "Marathi", "gu-IN": "Gujarati",
    "pa-IN": "Punjabi", "ur-IN": "Urdu", "hinglish-IN": "Hinglish",
}

TRANSLATE_CODES = {
    "en-IN": "en", "hi-IN": "hi", "ta-IN": "ta", "te-IN": "te",
    "bn-IN": "bn", "kn-IN": "kn", "ml-IN": "ml", "mr-IN": "mr",
    "gu-IN": "gu", "pa-IN": "pa", "ur-IN": "ur", "hinglish-IN": "en",
}

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

print("Loading speech model, please wait...")
whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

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

# ── Initialize the 8-Agent Orchestrator ──
retriever = vectordb.as_retriever(search_kwargs={"k": 5})
print("Initializing AI Legal Operating System (8-Agent Pipeline)...")
orchestrator = VoxLegalOrchestrator(llm=llm, retriever=retriever, verbose=True)
print("✅ All agents ready.")

# Prompt template (tone + language are injected via the question text)
prompt_template = """You are an expert Indian legal assistant.
Use the following sections of Indian law to answer the question.
Always cite the specific Act and Section number in your answer.
If the answer is not in the provided context, say so clearly.
{lang_instruction}

Legal Context:
{context}

Question: {question}

Legal Answer:"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question", "lang_instruction"]
)

TONE_INSTRUCTIONS = {
    "empathetic": "warm, caring, and reassuring",
    "calm": "measured, calm, and clear",
    "professional": "professional, confident, and precise",
}


@app.route("/")
def index():
    return render_template("index.html")


# ══════════════════════════════════════════════════════════════
# NEW: 8-Agent Pipeline Endpoints
# ══════════════════════════════════════════════════════════════

@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Run the full 8-agent pipeline (synchronous).
    Returns structured analysis with case profile, legal summary,
    procedure guide, document checklist, and risk assessment.
    """
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    tone = data.get("tone", "empathetic")
    lang = data.get("lang", "en-IN")
    history = data.get("chat_history", [])

    if not question:
        return jsonify({"error": "Question is required"}), 400

    try:
        result = orchestrator.run(
            query=question,
            tone=tone,
            lang=lang,
            chat_history=history,
        )
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/analyze_stream", methods=["POST"])
def analyze_stream():
    """
    Run the 8-agent pipeline with Server-Sent Events (SSE).
    Streams per-agent updates so the frontend can show progress.
    """
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    tone = data.get("tone", "empathetic")
    lang = data.get("lang", "en-IN")
    history = data.get("chat_history", [])

    if not question:
        return jsonify({"error": "Question is required"}), 400

    def generate():
        try:
            for event in orchestrator.run_streaming(
                query=question,
                tone=tone,
                lang=lang,
                chat_history=history,
            ):
                yield f"data: {event}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream")


# ══════════════════════════════════════════════════════════════
# EXISTING: Legacy Endpoints (kept for backward compatibility)
# ══════════════════════════════════════════════════════════════

@app.route("/api/query", methods=["POST"])
def query():
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    tone = data.get("tone", "empathetic")
    lang = data.get("lang", "en-IN")

    if not question:
        return jsonify({"error": "Question is required"}), 400

    tone_instruction = TONE_INSTRUCTIONS.get(tone, TONE_INSTRUCTIONS["empathetic"])

    # Build language instruction
    lang_name = LANGUAGE_NAMES.get(lang, "English")
    if lang != "en-IN":
        lang_instruction = f"IMPORTANT: You MUST respond entirely in {lang_name}. Translate legal terms and your full answer into {lang_name}."
    else:
        lang_instruction = ""

    full_question = f"(Respond in a {tone_instruction} tone.) {question}"

    # Build a per-request prompt with the language instruction baked in
    request_prompt = PromptTemplate(
        template=f"""You are an expert Indian legal assistant.
Use the following sections of Indian law to answer the question.
Always cite the specific Act and Section number in your answer.
If the answer is not in the provided context, say so clearly.
{lang_instruction}

Legal Context:
{{context}}

Question: {{question}}

Legal Answer:""",
        input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": request_prompt},
        return_source_documents=True,
    )

    try:
        result = qa_chain.invoke({"query": full_question})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    answer = result["result"].strip()
    sources = []
    for doc in result.get("source_documents", []):
        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
        })

    return jsonify({"answer": answer, "sources": sources})


@app.route("/api/query_stream", methods=["POST"])
def query_stream():
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    tone = data.get("tone", "empathetic")
    lang = data.get("lang", "en-IN")
    history = data.get("chat_history", [])

    if not question:
        return jsonify({"error": "Question is required"}), 400

    tone_instruction = TONE_INSTRUCTIONS.get(tone, TONE_INSTRUCTIONS["empathetic"])

    # Build chat history string
    history_str = ""
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n\n"

    full_question = f"(Respond in a {tone_instruction} tone.) {question}"

    # Manual retrieval
    docs = retriever.invoke(full_question)
    context = "\n\n".join([f"Document from {d.metadata.get('source', 'Unknown')} (Page {d.metadata.get('page', '?')}):\n{d.page_content}" for d in docs])

    if lang == "hinglish-IN":
        lang_instruction = "IMPORTANT: You MUST respond in conversational Hinglish (a mix of Hindi and English, written in the English alphabet). Do NOT use Devanagari script."
    else:
        lang_instruction = "IMPORTANT: You MUST respond in English."

    # Prompt
    prompt_text = f"""You are an expert Indian legal assistant.
Use the following sections of Indian law to answer the question.
Always cite the specific Act and Section number in your answer.
If the answer is not in the provided context, say so clearly.
{lang_instruction}

Conversation History:
{history_str}

Legal Context:
{context}

Question: {full_question}

Legal Answer:"""

    def generate():
        try:
            target_lang = TRANSLATE_CODES.get(lang, "en")
            translator = None
            if target_lang != "en":
                from deep_translator import GoogleTranslator
                translator = GoogleTranslator(source='en', target=target_lang)

            newline = "\n"
            buffer = ""
            for chunk in llm.stream(prompt_text):
                if not translator:
                    yield f"data: {json.dumps({'type': 'token', 'text': chunk})}\n\n"
                else:
                    buffer += chunk
                    if any(p in chunk for p in ['.', '?', '!', newline]):
                        text_to_translate = buffer.strip()
                        if text_to_translate:
                            try:
                                translated = translator.translate(text_to_translate)
                                if translated:
                                    if not any(p in translated for p in ['.', '?', '!', '।']):
                                        translated += "।" if target_lang in ['hi', 'mr'] else "."
                                    yield f"data: {json.dumps({'type': 'token', 'text': translated + ' '})}\n\n"
                            except Exception as e:
                                print("Translation error:", e)
                        
                        if newline in chunk:
                            yield f"data: {json.dumps({'type': 'token', 'text': newline})}\n\n"
                        
                        buffer = ""

            if translator and buffer.strip():
                try:
                    translated = translator.translate(buffer.strip())
                    if translated:
                        yield f"data: {json.dumps({'type': 'token', 'text': translated + ' '})}\n\n"
                except:
                    pass

            sources = [{"source": d.metadata.get("source", "Unknown"), "page": d.metadata.get("page", "?")} for d in docs]
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    """Transcribe audio using faster-whisper and detect language."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".webm")
    audio_file.save(tmp.name)
    tmp.close()

    try:
        segments, info = whisper_model.transcribe(tmp.name, beam_size=5)
        text = " ".join([segment.text for segment in segments])
        detected_lang_code = info.language
        
        mapped_lang = "en-IN"
        for k, v in TRANSLATE_CODES.items():
            if v == detected_lang_code and k != "hinglish-IN":
                mapped_lang = k
                break
                
        return jsonify({
            "text": text.strip(),
            "detected_lang": mapped_lang
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(tmp.name):
            try:
                os.remove(tmp.name)
            except:
                pass


@app.route("/api/languages", methods=["GET"])
def get_languages():
    """Return available languages for the frontend."""
    langs = [{"code": k, "name": v["name"]} for k, v in LANGUAGES.items()]
    return jsonify({"languages": langs})


@app.route("/api/tts", methods=["POST"])
def tts():
    """Generate human-like speech using Microsoft Neural voices via edge-tts."""
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    lang = data.get("lang", "en-IN")

    if not text:
        return jsonify({"error": "Text is required"}), 400

    voice = LANGUAGES.get(lang, LANGUAGES["en-IN"])["voice"]

    # Generate audio to a temp file
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp.close()

    if voice == "gtts":
        # Fallback to Google TTS for languages not supported by edge-tts (e.g. Punjabi)
        tts_lang = TRANSLATE_CODES.get(lang, "en")
        gtts_obj = gTTS(text=text, lang=tts_lang)
        gtts_obj.save(tmp.name)
    else:
        # Use Microsoft edge-tts
        communicate = edge_tts.Communicate(text, voice)
        asyncio.run(communicate.save(tmp.name))

    try:
        return send_file(
            tmp.name,
            mimetype="audio/mpeg",
            as_attachment=False,
            download_name="speech.mp3",
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        # Clean up after a short delay (Flask needs to finish sending)
        import threading
        def cleanup():
            import time
            time.sleep(5)
            try:
                os.remove(tmp.name)
            except OSError:
                pass
        threading.Thread(target=cleanup, daemon=True).start()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
