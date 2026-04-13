import whisper
import sounddevice as sd
from scipy.io.wavfile import write
import requests
import pyttsx3
import multiprocessing

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ---- Config ----
SAMPLE_RATE = 16000
DURATION = 5
OLLAMA_URL = "http://localhost:11434/api/generate"

# ---- Models ----
stt_model = whisper.load_model("base")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
tts_engine = pyttsx3.init()

# ---- Memory ----
memory = [
    "User likes Italian food",
    "User prefers quick meals",
    "User goes to the gym regularly"
]

conversation_history = []

print("Voice AI Agent started. Speak after the prompt...\n")

def speak_worker(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def speak(text):
    p = multiprocessing.Process(target=speak_worker, args=(text,))
    p.start()
    p.join()


def main():
    while True:
        input("Press ENTER to speak (or CTRL+C to exit)")

        # ---- Record audio ----
        print("Recording...")
        audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
        sd.wait()
        write("input.wav", SAMPLE_RATE, audio)

        # ---- Speech to text ----
        result = stt_model.transcribe("input.wav")
        query = result["text"].strip()

        print("\nYou said:", query)

        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        # ---- Retrieve memory ----
        memory_embeddings = embedding_model.encode(memory)
        query_embedding = embedding_model.encode([query])

        scores = cosine_similarity(query_embedding, memory_embeddings)[0]
        top_indices = scores.argsort()[-2:][::-1]
        relevant_memory = [memory[i] for i in top_indices]

        # ---- Conversation history ----
        history_text = "\n".join(conversation_history[-4:])
        context = "\n".join(relevant_memory)

        # ---- Prompt ----
        prompt = f"""
            You are a helpful AI assistant.

            Long-term context:
            {context}

            Conversation history:
            {history_text}

            User question:
            {query}

            Answer:
            """

        # ---- LLM ----
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False
            }
        )

        answer = response.json()["response"]

        print("\nAgent:", answer)

        # ---- Speak ----
        speak(answer)

        # ---- Update memory ----
        conversation_history.append(f"User: {query}")
        conversation_history.append(f"Agent: {answer}")



    pass





if __name__ == "__main__":
    main()