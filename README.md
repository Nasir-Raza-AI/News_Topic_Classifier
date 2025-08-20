# 📰 News Topic Classifier Using BERT

This project fine-tunes **BERT (bert-base-uncased)** on the **AG News Dataset** to classify news headlines into four categories:

- 🌍 World  
- 🏅 Sports  
- 💼 Business  
- 🔬 Science & Technology  

It also includes a **Streamlit app** for live interaction, where you can type a headline and instantly get the predicted news category.

---

## 🚀 Features
- Fine-tunes **BERT** using Hugging Face Transformers
- Uses **AG News Dataset** from Hugging Face Datasets
- Evaluation with **Accuracy** and **F1-score**
- **Streamlit-based deployment** for real-time headline classification
- Easily extendable to other datasets & categories

---

## 📂 Project Structure
├── train.py # Training script (fine-tunes BERT on AG News)
├── app.py # Streamlit app for live interaction
├── requirements.txt # Project dependencies
└── README.md # Project documentation

---

## 📊 Dataset
- **AG News** (available on Hugging Face Datasets)  
- Contains **120,000 training** and **7,600 test** samples  
- Labels:
  - `0` → World
  - `1` → Sports
  - `2` → Business
  - `3` → Sci/Tech

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

git clone https://github.com/Nasir-Raza-AI/News-Topic-Classifier.git
cd News-Topic-Classifier

---

**3️⃣ Install dependencies**

pip install -r requirements.txt

---

**4️⃣ Train the model**

python train.py
This will:

Download AG News

Fine-tune BERT

Save the model and tokenizer in ./bert-ag-news/

---

**5️⃣ Run the Streamlit app**

streamlit run app.py
Now open the given local URL in your browser and try classifying headlines!

🧪 Example
Input:

arduino

"NASA announces new mission to study Mars atmosphere"
Output:

Prediction: Sci/Tech  
Confidence:
- World: 0.05  
- Sports: 0.02  
- Business: 0.10  
- Sci/Tech: 0.83

---

**📈 Evaluation**
The model is evaluated using:

Accuracy

F1-score (macro & weighted)

---

**🔮 Future Improvements**
Add support for multilingual datasets

Use lighter models like DistilBERT for faster inference

Containerize with Docker for easier deployment

Deploy on Hugging Face Spaces or Streamlit Cloud

---

**🛠️ Skills Gained**
NLP with Transformers

Fine-tuning & transfer learning

Evaluation metrics for classification

Lightweight model deployment with Streamlit

---

**📜 License**
This project is licensed under the MIT License.
Feel free to use, modify, and share! 🚀
