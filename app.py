import streamlit as st
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


nltk.download('punkt')
nltk.download('punkt_tab')


st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------------- CSS ---------------- #
st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#0f172a,#1e1b4b,#312e81);
color:white;
}

#MainMenu, footer, header{
visibility:hidden;
}

/* Title Card */
.title{
text-align:center;
padding:20px;
background:rgba(255,255,255,0.08);
backdrop-filter:blur(20px);
border-radius:25px;
margin-bottom:25px;
}

/* User Chat Bubble */
.user{
background:#7c3aed;
padding:15px;
border-radius:20px;
margin:10px 0;
color:white;
}

/* Bot Chat Bubble */
.bot{
background:#1e293b;
padding:15px;
border-radius:20px;
margin:10px 0;
color:white;
}

/* Ask AI Button */
.stButton button{
background:linear-gradient(90deg,#8B5CF6,#EC4899);
color:white;
height:50px;
border:none;
border-radius:20px;
font-size:18px;
font-weight:bold;
width:100%;
}

/* Input Box */
.stTextInput input{
background:white !important;
color:black !important;
border-radius:15px;
}

/* Placeholder */
.stTextInput input::placeholder{
color:gray !important;
}

</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class='title'>
<h1>🤖 AI FAQ Chatbot</h1>
<p>Ask me anything about AI, Python and Machine Learning</p>
</div>
""", unsafe_allow_html=True)


faq = pd.read_csv("faq.csv")

questions = faq["Question"]
answers = faq["Answer"]


def preprocess(text):
    text = str(text).lower()
    tokens = word_tokenize(text)
    return " ".join(tokens)

processed_questions = questions.apply(preprocess)


vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)


def get_answer(user_question):
    user_question = preprocess(user_question)

    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(user_vector, X)

    index = similarity.argmax()

    if similarity[0][index] > 0.2:
        return answers.iloc[index]
    else:
        return "❌ Sorry, I couldn't find an answer."


if "messages" not in st.session_state:
    st.session_state.messages = []


st.markdown(
"""
<h4 style='color:black;
background:white;
padding:10px;
border-radius:10px;'>
Ask a question
</h4>
""",
unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)


question = st.text_input(
    "",
    placeholder="Type your question here...",
    label_visibility="collapsed"
)


if st.button("🚀 Ask AI"):

    if question:

        response = get_answer(question)

        st.session_state.messages.append(
            ("You", question)
        )

        st.session_state.messages.append(
            ("Bot", response)
        )


for sender, message in st.session_state.messages:

    if sender == "You":
        st.markdown(
            f"<div class='user'>👤 {message}</div>",
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            f"<div class='bot'>🤖 {message}</div>",
            unsafe_allow_html=True
        )
