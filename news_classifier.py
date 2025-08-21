import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from transformers import pipeline
from datasets import Dataset, load_dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import torch
from torch.utils.data import DataLoader
import time
import random

# Set page configuration
st.set_page_config(
    page_title="News Topic Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main-header {font-size: 3rem; color: #1f77b4; text-align: center;}
    .sub-header {font-size: 1.5rem; color: #ff7f0e; border-bottom: 2px solid #ff7f0e; padding-bottom: 0.3rem;}
    .info-text {background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 20px;}
    .stButton>button {width: 100%; background-color: #4CAF50; color: white;}
    .result-box {padding: 20px; border-radius: 10px; margin: 10px 0px; background-color: #f9f9f9; border-left: 5px solid #4CAF50;}
    .metric-box {background-color: #f0f2f6; padding: 15px; border-radius: 10px; text-align: center; margin: 5px;}
    </style>
    """, unsafe_allow_html=True)

# App title and description
st.markdown('<h1 class="main-header">📰 News Topic Classifier Using BERT</h1>', unsafe_allow_html=True)
st.markdown("""
    <div class="info-text">
    This application demonstrates fine-tuning a BERT model to classify news headlines into topic categories using the AG News dataset.
    You can train the model, evaluate its performance, and use it for live predictions.
    </div>
    """, unsafe_allow_html=True)

# Initialize session state for model and data
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'dataset_loaded' not in st.session_state:
    st.session_state.dataset_loaded = False
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'dataset' not in st.session_state:
    st.session_state.dataset = None

# Sidebar for navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Select Mode", 
                           ["About", "Load Data", "Train Model", "Evaluate", "Live Prediction"])

# Load dataset function
@st.cache_resource
def load_ag_news():
    try:
        dataset = load_dataset("ag_news")
        return dataset
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

# Tokenization function
def tokenize_function(examples):
    return st.session_state.tokenizer(
        examples["text"], 
        padding="max_length", 
        truncation=True, 
        max_length=128
    )

# Model training function
def train_model():
    # Show training progress
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Load and prepare dataset
    status_text.text("Loading dataset...")
    dataset = load_ag_news()
    progress_bar.progress(10)
    
    if dataset is None:
        st.error("Failed to load dataset")
        return
    
    # Initialize tokenizer
    status_text.text("Initializing tokenizer...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    st.session_state.tokenizer = tokenizer
    progress_bar.progress(20)
    
    # Tokenize the dataset
    status_text.text("Tokenizing dataset...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    progress_bar.progress(40)
    
    # Format dataset for PyTorch
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    progress_bar.progress(50)
    
    # Initialize model
    status_text.text("Initializing model...")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased", 
        num_labels=4
    )
    progress_bar.progress(60)
    
    # Define training arguments
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    # Initialize Trainer
    status_text.text("Starting training...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"].select(range(2000)),  # Smaller subset for demo
        eval_dataset=tokenized_datasets["test"].select(range(500)),
        tokenizer=tokenizer,
    )
    
    # Train the model
    trainer.train()
    progress_bar.progress(90)
    
    # Save trainer to session state
    st.session_state.trainer = trainer
    st.session_state.model_trained = True
    st.session_state.dataset = dataset
    progress_bar.progress(100)
    status_text.text("Training completed!")
    
    return trainer

# Evaluation function
def evaluate_model():
    if st.session_state.trainer is None:
        st.error("Please train the model first.")
        return
    
    # Get predictions
    predictions = st.session_state.trainer.predict(st.session_state.dataset["test"].select(range(1000)))
    preds = np.argmax(predictions.predictions, axis=-1)
    
    # Calculate metrics
    accuracy = accuracy_score(predictions.label_ids, preds)
    f1 = f1_score(predictions.label_ids, preds, average="weighted")
    
    # Create confusion matrix
    cm = confusion_matrix(predictions.label_ids, preds)
    
    return accuracy, f1, cm, predictions.label_ids, preds

# Display different pages based on selection
if app_mode == "About":
    st.markdown('<h2 class="sub-header">About This Project</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Objective
        This application demonstrates how to fine-tune a BERT model for news topic classification.
        
        ### Dataset
        We use the AG News dataset, which contains 120,000 training and 7,600 testing samples 
        across 4 categories:
        - World (0)
        - Sports (1)
        - Business (2)
        - Sci/Tech (3)
        
        ### Model
        We use the `bert-base-uncased` model from Hugging Face, which has 110M parameters 
        and provides a strong baseline for text classification tasks.
        
        ### Skills Gained
        - NLP using Transformers
        - Transfer learning & fine-tuning
        - Evaluation metrics for text classification
        - Lightweight model deployment with Streamlit
        """)
    
    with col2:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/2/22/HuggingFace_logo.svg/1200px-HuggingFace_logo.svg.png", 
                 width=200, caption="Hugging Face Transformers")
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/7/79/Streamlit.png/600px-Streamlit.png", 
                 width=200, caption="Streamlit")
        st.image("https://miro.medium.com/v2/resize:fit:1400/1*4ks2sYrZbwNYTlCkaCSUqw.png", 
                 width=200, caption="BERT Architecture")

elif app_mode == "Load Data":
    st.markdown('<h2 class="sub-header">Load and Explore Dataset</h2>', unsafe_allow_html=True)
    
    if st.button("Load AG News Dataset"):
        with st.spinner("Loading dataset..."):
            dataset = load_ag_news()
            if dataset is not None:
                st.session_state.dataset = dataset
                st.session_state.dataset_loaded = True
                st.success("Dataset loaded successfully!")
    
    if st.session_state.dataset_loaded:
        st.subheader("Dataset Overview")
        st.write(f"Training samples: {len(st.session_state.dataset['train'])}")
        st.write(f"Test samples: {len(st.session_state.dataset['test'])}")
        
        # Show sample data
        st.subheader("Sample Data")
        sample_data = st.session_state.dataset['train'].select(range(5))
        sample_df = pd.DataFrame({
            'Text': sample_data['text'],
            'Label': sample_data['label']
        })
        st.dataframe(sample_df)
        
        # Show label distribution
        st.subheader("Label Distribution")
        labels = st.session_state.dataset['train']['label']
        label_counts = pd.Series(labels).value_counts().sort_index()
        
        fig, ax = plt.subplots()
        sns.barplot(x=['World', 'Sports', 'Business', 'Sci/Tech'], y=label_counts.values, ax=ax)
        ax.set_title('Number of Samples per Category')
        ax.set_ylabel('Count')
        plt.xticks(rotation=45)
        st.pyplot(fig)

elif app_mode == "Train Model":
    st.markdown('<h2 class="sub-header">Train BERT Model</h2>', unsafe_allow_html=True)
    
    if not st.session_state.dataset_loaded:
        st.warning("Please load the dataset first from the 'Load Data' section.")
    else:
        st.info("""
        We will fine-tune the BERT model on the AG News dataset. 
        For demonstration purposes, we'll use a subset of the data to speed up training.
        """)
        
        if st.button("Start Training"):
            with st.spinner("Training in progress. This may take a few minutes..."):
                trainer = train_model()
            
            if st.session_state.model_trained:
                st.balloons()
                st.success("Model trained successfully!")

elif app_mode == "Evaluate":
    st.markdown('<h2 class="sub-header">Evaluate Model Performance</h2>', unsafe_allow_html=True)
    
    if not st.session_state.model_trained:
        st.warning("Please train the model first from the 'Train Model' section.")
    else:
        if st.button("Evaluate Model"):
            with st.spinner("Evaluating model..."):
                accuracy, f1, cm, true_labels, preds = evaluate_model()
            
            # Display metrics
            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                st.metric("Accuracy", f"{accuracy:.4f}")
                st.markdown('</div>', unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                st.metric("F1 Score", f"{f1:.4f}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Display confusion matrix
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=['World', 'Sports', 'Business', 'Sci/Tech'],
                        yticklabels=['World', 'Sports', 'Business', 'Sci/Tech'],
                        ax=ax)
            ax.set_xlabel('Predicted Labels')
            ax.set_ylabel('True Labels')
            ax.set_title('Confusion Matrix')
            st.pyplot(fig)
            
            # Show some example predictions
            st.subheader("Example Predictions")
            examples_to_show = 5
            test_subset = st.session_state.dataset["test"].select(range(examples_to_show))
            
            for i in range(examples_to_show):
                true_label = true_labels[i]
                pred_label = preds[i]
                label_names = ['World', 'Sports', 'Business', 'Sci/Tech']
                
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.write(f"**Text:** {test_subset[i]['text']}")
                with col2:
                    st.write(f"**True:** {label_names[true_label]}")
                with col3:
                    color = "green" if true_label == pred_label else "red"
                    st.write(f"**Predicted:** :{color}[{label_names[pred_label]}]")

elif app_mode == "Live Prediction":
    st.markdown('<h2 class="sub-header">Live News Classification</h2>', unsafe_allow_html=True)
    
    if not st.session_state.model_trained:
        st.warning("Please train the model first from the 'Train Model' section.")
    else:
        # Example headlines
        examples = [
            "Apple announces new iPhone with revolutionary features",
            "Football team wins championship after dramatic final",
            "Stock market reaches all-time high amid economic recovery",
            "Scientists discover new species in deep ocean exploration"
        ]
        
        st.info("Enter a news headline or select an example to see the model prediction.")
        
        # Input methods
        input_method = st.radio("Choose input method:", 
                               ["Type your own", "Select example"])
        
        if input_method == "Type your own":
            user_input = st.text_area("Enter news headline:", height=100)
        else:
            selected_example = st.selectbox("Select an example:", examples)
            user_input = st.text_area("Edit the example or use as-is:", value=selected_example, height=100)
        
        if st.button("Classify") and user_input:
            with st.spinner("Classifying..."):
                # Tokenize input
                inputs = st.session_state.tokenizer(user_input, return_tensors="pt", 
                                                  truncation=True, padding=True, max_length=128)
                
                # Get prediction
                model = st.session_state.trainer.model
                with torch.no_grad():
                    outputs = model(**inputs)
                
                # Process output
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probs, dim=1).item()
                confidence = probs[0][predicted_class].item()
                
                # Map class index to label name
                label_names = ['World News', 'Sports', 'Business', 'Science/Technology']
                
                # Display result
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                st.subheader("Prediction Result")
                st.write(f"**Headline:** {user_input}")
                st.write(f"**Predicted Category:** {label_names[predicted_class]}")
                st.write(f"**Confidence:** {confidence:.2%}")
                
                # Show confidence for all classes
                st.subheader("Confidence by Category")
                for i, label in enumerate(label_names):
                    st.write(f"{label}: {probs[0][i]:.2%}")
                
                st.markdown('</div>', unsafe_allow_html=True)