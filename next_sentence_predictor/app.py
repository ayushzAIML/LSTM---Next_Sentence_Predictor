import streamlit as st
import numpy as np
import pickle
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
import string

# Page configuration
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🔮",
    layout="centered"
)

# Load model and tokenizer (cached for performance)
@st.cache_resource
def load_resources():
    model = load_model("LSTM_model.h5")
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('max_len.pkl', 'rb') as f:
        max_len = pickle.load(f)
    return model, tokenizer, max_len

# Create index to word mapping
def get_index_to_word(tokenizer):
    index_to_word = {}
    for word, index in tokenizer.word_index.items():
        index_to_word[index] = word
    return index_to_word

# Predict next word
def predict_next_word(model, tokenizer, text, max_len, index_to_word):
    text = text.lower()
    # Remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    text = text.translate(translator)
    
    sequence = tokenizer.texts_to_sequences([text])
    sequence = pad_sequences(sequence, maxlen=max_len, padding='pre')
    prediction = model.predict(sequence, verbose=0)
    prediction_index = np.argmax(prediction)
    
    if prediction_index in index_to_word:
        return index_to_word[prediction_index]
    return ""

# Generate multiple words
def generate_text(model, tokenizer, max_len, initial_text, n_words, index_to_word):
    generated_sequence = initial_text
    for _ in range(n_words):
        next_word = predict_next_word(model, tokenizer, generated_sequence, max_len, index_to_word)
        if next_word == "":
            break
        generated_sequence += " " + next_word
    return generated_sequence

# Main App
def main():
    # Load resources
    model, tokenizer, max_len = load_resources()
    index_to_word = get_index_to_word(tokenizer)
    
    # Header
    st.title("🔮 Next Word Predictor")
    st.markdown("*Powered by LSTM Neural Network*")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("⚙️ Settings")
    prediction_mode = st.sidebar.radio(
        "Prediction Mode",
        ["Single Word", "Multiple Words"]
    )
    
    if prediction_mode == "Multiple Words":
        num_words = st.sidebar.slider(
            "Number of words to predict",
            min_value=1,
            max_value=20,
            value=5
        )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Info")
    st.sidebar.markdown(f"- **Max Sequence Length:** {max_len}")
    st.sidebar.markdown(f"- **Vocabulary Size:** {len(tokenizer.word_index)}")
    
    # Main content
    st.subheader("📝 Enter your text")
    user_input = st.text_area(
        "Type a sentence or phrase:",
        placeholder="e.g., The meaning of life is...",
        height=100
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        predict_btn = st.button("🚀 Predict", type="primary")
    with col2:
        clear_btn = st.button("🗑️ Clear")
    
    if clear_btn:
        st.rerun()
    
    # Prediction
    if predict_btn:
        if user_input.strip():
            with st.spinner("Predicting..."):
                if prediction_mode == "Single Word":
                    next_word = predict_next_word(
                        model, tokenizer, user_input, max_len, index_to_word
                    )
                    
                    st.markdown("---")
                    st.subheader("🎯 Prediction Result")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Your Input:**")
                        st.info(user_input)
                    with col2:
                        st.markdown("**Predicted Next Word:**")
                        st.success(f"**{next_word}**")
                    
                    # Show complete sentence
                    st.markdown("**Complete Sentence:**")
                    st.write(f"*{user_input} **{next_word}***")
                    
                else:
                    generated = generate_text(
                        model, tokenizer, max_len, user_input, num_words, index_to_word
                    )
                    
                    st.markdown("---")
                    st.subheader("🎯 Generated Text")
                    
                    st.markdown("**Your Input:**")
                    st.info(user_input)
                    
                    st.markdown("**Generated Text:**")
                    st.success(generated)
                    
                    # Highlight new words
                    new_words = generated[len(user_input):].strip()
                    if new_words:
                        st.markdown(f"**New words added:** *{new_words}*")
        else:
            st.warning("⚠️ Please enter some text first!")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray;'>
            <p>Built with ❤️ using Streamlit & TensorFlow</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
