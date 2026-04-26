📄 AI Document Question Answering System (Semantic Search + FAISS)

An interactive **AI-powered Document Question Answering Web App** that allows users to query multiple PDF documents through a chat interface.

The system uses **semantic chunking, overlap context preservation, and FAISS vector search** to retrieve accurate and relevant answers efficiently.

---

## 🚀 Features

- 📥 Extract text from multiple PDF documents  
- ✂️ Sentence-level text processing  
- 🧠 **Semantic chunking with overlap** for better context retention  
- 🧠 Embeddings using **Sentence Transformers (all-MiniLM-L6-v2)**  
- ⚡ Fast retrieval using **FAISS vector database**  
- 💬 Interactive **chat-based UI (Streamlit)**  
- 📊 Displays **Top-K (3) relevant results with scores**  
- 🧹 Cleaned and optimized code for better performance  
- ⚡ Uses **Streamlit caching** for faster loading  

---

## 🛠️ Tech Stack

- Python  
- Streamlit  
- Sentence Transformers  
- FAISS  
- NumPy  
- NLTK  
- PyPDF2  

---

## ⚙️ How It Works

1. Load PDF documents and extract text  
2. Split text into sentences  
3. Generate embeddings for sentences  
4. Create **semantic chunks with overlap**:
   - Group sentences based on similarity  
   - Preserve context using overlap  
5. Convert chunks into embeddings  
6. Store embeddings in **FAISS index**  
7. Convert user query into embedding  
8. Retrieve **Top-K relevant chunks**  
9. Display results in a **chat interface**  

---

## ▶️ How to Run

1. Clone the repository:
```bash
git clone https://github.com/Prem507/Advanced-NLP.git
cd Advanced-NLP
Install dependencies:
Bash
pip install streamlit nltk numpy faiss-cpu sentence-transformers PyPDF2 scikit-learn
Run the application:
Bash
streamlit run app.py
Open the browser and start asking questions.
💡 Example
Input:

What is leave policy?
Output:

Result 1:
Employees are entitled to leave as per company policy...
Score: 0.42

Result 2:
Leave rules are defined in the employee handbook...
Score: 0.55
📂 Project Structure

Advanced-NLP/
│── data/ (PDF files)
│── app.py
│── main.py
│── README.md
📈 Key Improvements
Keyword search → Semantic search (embeddings)
Fixed chunking → Semantic chunking + overlap
Linear search → FAISS vector search
CLI → Interactive Streamlit web app
Basic output → Chat-based UI with improved UX
📈 Future Improvements
Add LLM (OpenAI / Llama) → complete RAG system
Show document source (page number, file name)
Allow PDF upload via UI
Improve UI/UX design
Deploy on Streamlit Cloud / AWS
👨‍💻 Author
Prem Chandh
Aspiring Generative AI Engineer
GitHub: https://github.com/Prem507⁠�
⭐ Summary
This project demonstrates how to build a scalable, context-aware document retrieval system using semantic search, FAISS, and a user-friendly interface—forming the foundation for real-world RAG applications.
