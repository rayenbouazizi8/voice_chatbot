import streamlit as st
import speech_recognition as sr
import nltk
import string

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# Load and preprocess text data
STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

with open("data.txt", "r", encoding="utf-8") as f:
    data = f.read().replace("\n", " ")

original_sentences = sent_tokenize(data)

def preprocess(sentence):
    words = word_tokenize(sentence.lower())
    words = [LEMMATIZER.lemmatize(w) for w in words if w not in STOPWORDS and w not in string.punctuation]
    return " ".join(words)

processed_sentences = [preprocess(s) for s in original_sentences]

# Chatbot response
def get_response(user_input):
    processed_input = preprocess(user_input)
    corpus = processed_sentences + [processed_input]
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(corpus)
    similarity = cosine_similarity(tfidf[-1], tfidf[:-1])
    best_index = similarity.argmax()
    return original_sentences[best_index]

# Speech to text
def transcribe_speech():
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    with mic as source:
        st.info("🎙️ Listening... Speak now.")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        st.success(f"🗣️ Transcribed: {text}")
        return text
    except sr.UnknownValueError:
        st.error("Could not understand audio.")
    except sr.RequestError as e:
        st.error(f"API error: {e}")
    return None

# Streamlit interface
st.title("🤖 Voice-Enabled Chatbot")

input_mode = st.radio("Choose input mode:", ["Text", "Voice"])

user_input = None

if input_mode == "Text":
    user_input = st.text_input("Type your message:")
elif input_mode == "Voice":
    if st.button("Start Listening"):
        user_input = transcribe_speech()

if user_input:
    response = get_response(user_input)
    st.markdown("**🤖 Chatbot Response:**")
    st.write(response)
