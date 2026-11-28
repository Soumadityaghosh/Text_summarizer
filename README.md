# Amazon Fine Food Reviews – Text Summarization Using LSTM and Attention

## 📌 Project Overview

This project implements an **abstractive text summarization system** using Natural Language Processing (NLP) and Deep Learning. It takes lengthy Amazon Fine Food product reviews as input and generates concise, meaningful summaries automatically.

The model is built using a Sequence-to-Sequence (Seq2Seq) Encoder-Decoder architecture with **three stacked LSTM layers and an Attention mechanism** to capture important contextual information from customer reviews.

The project uses the Amazon Fine Food Reviews dataset available on Kaggle.

## 🎯 Objectives

- Process and clean raw customer reviews using NLP techniques.
- Remove HTML tags, stopwords, and unnecessary characters.
- Apply tokenization, stemming, and contraction expansion.
- Build an Encoder-Decoder architecture using LSTM networks.
- Implement an Attention mechanism to improve contextual understanding.
- Generate meaningful summaries from lengthy customer reviews.

## 📂 Dataset

**Dataset:** Amazon Fine Food Reviews

**Source:** [Kaggle – Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

The dataset contains customer reviews of various food products sold on Amazon.

Important columns used:

| Column | Description |
|---|---|
| `Text` | Full customer review (input) |
| `Summary` | Short review summary (target) |

The project initially loads 100,000 records from `Reviews.csv` and removes duplicate reviews and missing values before preprocessing.

## 🛠️ Technologies & Libraries

- **Python** – Core programming language
- **NumPy & Pandas** – Data manipulation and numerical operations
- **NLTK** – Natural Language Processing
- **BeautifulSoup** – HTML tag removal
- **TensorFlow / Keras** – Deep Learning model development
- **Scikit-learn** – Dataset splitting
- **Pickle** – Loading contraction mappings

## ⚙️ Project Workflow

### 1. Data Preprocessing

The input reviews and target summaries undergo several NLP preprocessing operations:

- Removal of HTML tags using BeautifulSoup.
- Conversion of text into lowercase.
- Word tokenization using NLTK.
- Removal of non-alphabetic tokens.
- Filtering words with fewer than four characters.
- Expansion of contractions using `contractions.pkl`.
- Removal of English stopwords.
- Application of Lancaster Stemming to input reviews.
- Addition of `sos` (Start of Sequence) and `eos` (End of Sequence) tokens to target summaries.

### 2. Dataset Preparation

- Extraction of unique words from input reviews and target summaries.
- Calculation of vocabulary sizes.
- Identification of the most frequently occurring sequence lengths.
- Splitting the dataset into training (80%) and testing (20%) sets.
- Conversion of text into numerical sequences using Keras Tokenizer.
- Padding sequences to ensure uniform input dimensions.

### 3. Model Architecture

The project uses a **Sequence-to-Sequence (Seq2Seq) Encoder-Decoder architecture with Attention**.

**Encoder:**
- Embedding layer with 500 dimensions.
- Three stacked LSTM layers.
- Hidden state and cell state from the final LSTM layer are passed to the decoder.

**Decoder:**
- Embedding layer with 500 dimensions.
- LSTM layer initialized using the encoder's final states.
- Attention layer to focus on relevant encoder outputs.
- Concatenation of decoder outputs and attention outputs.
- Dense layer with Softmax activation for word prediction.

The Attention mechanism helps the decoder focus on relevant parts of the original review while generating each summary word.

### 4. Model Training

The model is compiled and trained using the following configuration:

| Parameter | Value |
|---|---|
| Architecture | Seq2Seq Encoder-Decoder |
| Hidden Dimension | 500 |
| Encoder Layers | 3 LSTM layers |
| Decoder Layers | 1 LSTM layer |
| Attention | Keras Attention |
| Optimizer | RMSprop |
| Loss Function | Sparse Categorical Crossentropy |
| Batch Size | 512 |
| Epochs | 10 |
| Validation Split | 10% |
| Training/Test Split | 80:20 |

The trained model is saved in the `s2s` directory for subsequent inference.

### 5. Summary Generation

After training, separate encoder and decoder inference models are constructed.

When a new customer review is provided:

1. The review is cleaned using the same preprocessing pipeline.
2. The input text is converted into a numerical sequence.
3. The encoder generates contextual representations and hidden states.
4. The decoder predicts the summary one word at a time.
5. Generation continues until the `eos` token is encountered or the maximum output length is reached.

The generated text is then displayed as the predicted review summary.

## 📁 Project Structure

```text
Amazon-Review-Summarization/
│
├── Reviews.csv              # Amazon Fine Food Reviews dataset
├── contractions.pkl         # Contraction mapping dictionary
├── model_plot.png           # Model architecture visualization
├── s2s/                     # Saved Seq2Seq model
│
├── main.py                  # Main training and inference script
│
└── README.md                # Project documentation
```

*Note: The filenames and folder structure above represent a suggested organization. Adjust them according to your actual repository.*

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-repository-link>
cd Amazon-Review-Summarization
```

### 2. Install Dependencies

```bash
pip install numpy pandas nltk tensorflow scikit-learn beautifulsoup4 lxml
```

### 3. Download NLTK Resources

Run the following Python commands:

```python
import nltk

nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('punkt')
```

Depending on your NLTK version, you may also need:

```python
nltk.download('punkt_tab')
```

### 4. Prepare Dataset

Download the Amazon Fine Food Reviews dataset from Kaggle and place `Reviews.csv` in the project directory.

Ensure that `contractions.pkl` is also available in the project directory.

### 5. Run the Project

```bash
python main.py
```

Enter a customer review when prompted to generate its predicted summary.

## 💡 Example Usage

**Input:**

```text
Enter: This product tastes really good and has a
great flavor. I enjoy drinking it every morning.
The quality is excellent and I would definitely
recommend it to others.
```

**Output:**

```text
Predicted summary: great taste and quality
```

*Note: The output above is an illustrative example, not a verified prediction from the trained model.*

## 🔮 Future Improvements

- Experiment with Bidirectional LSTM layers.
- Optimize hyperparameters to improve summary quality.
- Implement Beam Search instead of Greedy Decoding.
- Evaluate generated summaries using ROUGE scores.
- Experiment with Transformer-based architectures such as T5 and BART.
- Deploy the summarization model through a Flask or Streamlit web application.



⭐ If you find this project useful, consider giving the repository a star!
