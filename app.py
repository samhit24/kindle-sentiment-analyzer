import streamlit as st
import pickle
import re
from bs4 import BeautifulSoup
import nltk

# --- Text Cleaning Function ---
# It's good practice to have the cleaning logic within the app
# to ensure consistency with how the model was trained.

# Download stopwords if not already present
try:
    stopwords = nltk.corpus.stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    stopwords = nltk.corpus.stopwords.words('english')

def clean_text(text):
    # Ensure text is a string and convert to lowercase
    text = str(text).lower()
    # Remove HTML tags
    text = BeautifulSoup(text, "lxml").get_text()
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove special characters, numbers, and punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# --- Load Saved Vectorizer and Model ---
# This part loads the files you created with pickle.
try:
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
except FileNotFoundError:
    st.error("Model or vectorizer files not found. Please ensure 'vectorizer.pkl' and 'model.pkl' are in the same directory as this app.py file.")
    st.stop()


# --- Streamlit App Interface ---
st.set_page_config(page_title="Kindle Sentiment Analyzer", page_icon="📖")

st.title("Kindle Review Sentiment Analyzer 📖")
st.write("Enter a review from a Kindle book to analyze whether its sentiment is positive or negative.")

# User input text area
user_input = st.text_area("Review Text:", height=150)

# "Analyze" button
if st.button("Analyze Sentiment"):
    if user_input:
        # 1. Clean the user's input text
        cleaned_input = clean_text(user_input)
        
        # 2. Vectorize the cleaned text and convert to a dense array
        vectorized_input = vectorizer.transform([cleaned_input]).toarray()
        
        # 3. Use the loaded model to make a prediction
        prediction = model.predict(vectorized_input)
        
        # 4. Display the result
        st.subheader("Result")
        if prediction[0] == 1:
            st.success("This appears to be a POSITIVE review! 👍")
        else:
            st.error("This appears to be a NEGATIVE review. 👎")
    else:
        st.warning("Please enter a review to analyze.")