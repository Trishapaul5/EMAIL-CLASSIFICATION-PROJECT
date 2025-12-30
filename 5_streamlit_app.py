"""
SMS SPAM CLASSIFIER - PART 5: STREAMLIT WEB APPLICATION
========================================================

INTERVIEW EXPLANATION:
----------------------
Streamlit is a Python framework for creating web apps with minimal code.
This app provides a user-friendly interface for our spam classifier.

WHY STREAMLIT?
- No HTML/CSS/JavaScript needed
- Pure Python
- Perfect for ML model deployment
- Interactive and fast
- Great for demos and MVPs

HOW TO RUN:
-----------
1. Install: pip install streamlit
2. Run: streamlit run 5_streamlit_app.py
3. Opens in browser automatically at http://localhost:8501

PROJECT STRUCTURE:
------------------
project/
├── vectorizer.pkl      # TF-IDF vectorizer (saved)
├── model.pkl          # Trained model (saved)
└── 5_streamlit_app.py # This file
"""

import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk

# Download NLTK data (only first time)
try:
    nltk.data.find('corpora/stopwords')
except:
    nltk.download('stopwords', quiet=True)
    
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt', quiet=True)
    
try:
    nltk.data.find('tokenizers/punkt_tab')
except:
    nltk.download('punkt_tab', quiet=True)

# Initialize stemmer
ps = PorterStemmer()

# ============================================================================
# TEXT PREPROCESSING FUNCTION (Same as training)
# ============================================================================
def transform_text(text):
    """
    Preprocess input text - MUST match training preprocessing exactly
    
    INTERVIEW TIP: 
    - This function must be identical to training preprocessing
    - Any difference will cause poor predictions
    - Called "preprocessing consistency" or "train-test skew"
    """
    text = text.lower()
    text = nltk.word_tokenize(text)
    
    # Remove non-alphanumeric
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Remove stop words and punctuation
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Stemming
    for i in text:
        y.append(ps.stem(i))
    
    return " ".join(y)

# ============================================================================
# LOAD SAVED MODELS
# ============================================================================
@st.cache_resource  # Cache models so they load only once
def load_models():
    """
    Load pre-trained vectorizer and model
    
    INTERVIEW TIP:
    - @st.cache_resource prevents reloading on every interaction
    - Makes app much faster
    - Models load once and stay in memory
    """
    try:
        tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
        model = pickle.load(open('model.pkl', 'rb'))
        return tfidf, model
    except FileNotFoundError:
        st.error("Error: Model files not found! Please train the model first.")
        st.stop()

# Load models
tfidf, model = load_models()

# ============================================================================
# STREAMLIT UI CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📱",
    layout="centered"
)

# ============================================================================
# APP HEADER
# ============================================================================
st.title("📱 SMS/Email Spam Classifier")
st.markdown("""
This app uses **Machine Learning** to detect spam messages.
Built with **Multinomial Naive Bayes** and **TF-IDF** vectorization.

**Model Performance:**
- Accuracy: 97.1%
- Precision: 100%
- Recall: 81.2%
""")

st.markdown("---")

# ============================================================================
# MAIN INPUT SECTION
# ============================================================================
st.subheader("Enter a message to classify:")

# Text input area
input_sms = st.text_area(
    "Message",
    height=150,
    placeholder="Type or paste your message here...",
    help="Enter any SMS or email message to check if it's spam"
)

# Create two columns for buttons
col1, col2, col3 = st.columns([1, 1, 2])

with col1:
    predict_button = st.button('🔍 Predict', type='primary', use_container_width=True)

with col2:
    clear_button = st.button('🗑️ Clear', use_container_width=True)

# Handle clear button
if clear_button:
    st.rerun()

# ============================================================================
# PREDICTION LOGIC
# ============================================================================
if predict_button:
    if input_sms.strip() == "":
        st.warning("⚠️ Please enter a message first!")
    else:
        # Show processing spinner
        with st.spinner('Analyzing message...'):
            # STEP 1: Preprocess the input
            transformed_sms = transform_text(input_sms)
            
            # STEP 2: Vectorize using TF-IDF
            vector_input = tfidf.transform([transformed_sms])
            
            # STEP 3: Make prediction
            result = model.predict(vector_input)[0]
            
            # STEP 4: Get prediction probability
            proba = model.predict_proba(vector_input)[0]
            
        # Display results
        st.markdown("---")
        st.subheader("📊 Prediction Results")
        
        # Display prediction with colored badge
        if result == 1:
            st.error("### 🚨 SPAM")
            st.markdown(f"""
            **Confidence:** {proba[1]*100:.2f}%
            
            This message appears to be **spam**. Common indicators:
            - Promotional language
            - Urgency or pressure tactics
            - Suspicious links or requests
            """)
        else:
            st.success("### ✅ NOT SPAM (HAM)")
            st.markdown(f"""
            **Confidence:** {proba[0]*100:.2f}%
            
            This message appears to be **legitimate**. Characteristics:
            - Normal conversational tone
            - No suspicious patterns
            - Genuine communication
            """)
        
        # Show processed text in expander
        with st.expander("🔍 View Processed Text"):
            st.markdown("**Original Message:**")
            st.info(input_sms)
            st.markdown("**After Preprocessing:**")
            st.code(transformed_sms)
            st.caption("""
            Preprocessing steps applied:
            1. Lowercasing
            2. Tokenization
            3. Removing special characters
            4. Removing stop words
            5. Stemming
            """)

# ============================================================================
# EXAMPLE MESSAGES SECTION
# ============================================================================
st.markdown("---")
st.subheader("📝 Try These Examples:")

# Example messages
spam_examples = [
    "URGENT! You have won a $1000 prize. Call now to claim your reward!",
    "Congratulations! You've been selected for a FREE vacation. Reply YES to accept.",
    "WINNER! Your number was drawn. Click here to claim £5000 cash prize NOW!"
]

ham_examples = [
    "Hey, are you free this evening? Let's grab dinner together.",
    "Thanks for the presentation today, it was really informative!",
    "Can you pick up some milk on your way home? We're out."
]

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Spam Examples:**")
    for i, example in enumerate(spam_examples, 1):
        if st.button(f"Example Spam {i}", key=f"spam_{i}", use_container_width=True):
            st.session_state.message = example
            st.rerun()
        st.caption(f"_{example[:50]}..._")

with col2:
    st.markdown("**Ham Examples:**")
    for i, example in enumerate(ham_examples, 1):
        if st.button(f"Example Ham {i}", key=f"ham_{i}", use_container_width=True):
            st.session_state.message = example
            st.rerun()
        st.caption(f"_{example[:50]}..._")

# ============================================================================
# ABOUT SECTION
# ============================================================================
st.markdown("---")
with st.expander("ℹ️ About This Project"):
    st.markdown("""
    ### How It Works
    
    This spam classifier uses a **Machine Learning pipeline**:
    
    1. **Text Preprocessing**
       - Converts text to lowercase
       - Removes punctuation and special characters
       - Eliminates common words (stop words)
       - Applies stemming to reduce words to root form
    
    2. **Feature Extraction (TF-IDF)**
       - Converts text to numerical features
       - Weighs words by importance
       - Creates a 3000-dimensional feature vector
    
    3. **Classification (Multinomial Naive Bayes)**
       - Probabilistic classifier
       - Fast and efficient
       - Excellent for text classification
    
    ### Model Performance
    
    Tested on 1,115 messages:
    - **Accuracy:** 97.1%
    - **Precision:** 100% (no false spam alerts!)
    - **Recall:** 81.2%
    
    ### Dataset
    
    Trained on **UCI SMS Spam Collection**:
    - 5,574 messages
    - 13.4% spam, 86.6% ham
    - Real SMS messages
    
    ### Technologies Used
    
    - **Python 3.x**
    - **Scikit-learn** - Machine learning
    - **NLTK** - Natural language processing
    - **Streamlit** - Web interface
    - **Pandas** - Data manipulation
    
    ---
    
    **Built for educational purposes** | Machine Learning Project
    """)

