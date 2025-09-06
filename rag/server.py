import os
import faiss
import google.generativeai as genai
import PyPDF2
import numpy as np
import pickle
import tempfile
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import logging

# Load environment variables
load_dotenv()
genai.configure(api_key=os.getenv('GEMINAI_API'))

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
ALLOWED_EXTENSIONS = {'pdf'}

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self):
        self.index = None
        self.chunks = []
        self.metadata = []
        self.total_pages = 0
        self.document_name = ""
        
    def get_embedding(self, text, task_type="retrieval_document"):
        try:
            result = genai.embed_content(
                model="models/embedding-001",
                content=text,
                task_type=task_type
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return [0.0] * 768
    
    def process_pdf(self, pdf_file_path, filename):
        logger.info(f"📄 Processing PDF: {filename}")
        
        try:
            with open(pdf_file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                self.total_pages = len(pdf_reader.pages)
                
                page_texts = []
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    page_texts.append({
                        'text': page_text,
                        'page_number': page_num + 1
                    })
                
                full_text = ''.join([p['text'] for p in page_texts])
                
            logger.info(f"📊 Total pages: {self.total_pages}")
            
            self.chunks = []
            self.metadata = []
            chunk_size = 500
            overlap = 100
            
            for i in range(0, len(full_text), chunk_size - overlap):
                chunk_text = full_text[i:i + chunk_size]
                if chunk_text.strip():
                    self.chunks.append(chunk_text)
                    
                    estimated_page = min((i // (len(full_text) // self.total_pages)) + 1, self.total_pages)
                    self.metadata.append({
                        'start_pos': i,
                        'estimated_page': estimated_page,
                        'chunk_index': len(self.chunks) - 1
                    })
            
            logger.info(f"✂️ Created {len(self.chunks)} chunks")
            
            embeddings = []
            for i, chunk in enumerate(self.chunks):
                if i % 10 == 0:
                    logger.info(f"Processing chunk {i + 1}/{len(self.chunks)}")
                embedding = self.get_embedding(chunk)
                embeddings.append(embedding)
            
            embeddings = np.array(embeddings)
            embedding_dim = len(embeddings[0]) if len(embeddings) > 0 else 768
            self.index = faiss.IndexFlatIP(embedding_dim)
            self.index.add(embeddings.astype('float32'))
            
            self.document_name = filename
            logger.info("✅ Vector database created successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            return False
    
    def ask_question(self, question):
        if self.index is None or len(self.chunks) == 0:
            raise ValueError("No document has been processed yet. Please upload a PDF first.")
        
        try:
            query_embedding = self.get_embedding(question, task_type="retrieval_query")
            query_vector = np.array(query_embedding).reshape(1, -1)
            
            scores, indices = self.index.search(query_vector.astype('float32'), 3)
            
            context_parts = []
            relevant_chunks = []
            
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self.chunks):
                    chunk_text = self.chunks[idx]
                    page_num = self.metadata[idx]['estimated_page']
                    
                    context_parts.append(f"[Page {page_num}]: {chunk_text}")
                    relevant_chunks.append({
                        "chunk_number": i + 1,
                        "page_number": page_num,
                        "similarity_score": float(score),
                        "content": chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
                    })
            
            context = '\n\n'.join(context_parts)
            
            model = genai.GenerativeModel('gemini-2.5-flash')
            
            prompt = f"""You are answering questions about a {self.total_pages}-page document titled "{self.document_name}". 
            When providing answers, mention page numbers when relevant.
            
            Context from the document:
            {context}
            
            Question: {question}
            
            Please provide a comprehensive answer based on the context above:"""
            
            response = model.generate_content(prompt)
            
            return {
                "answer": response.text,
                "relevant_chunks": relevant_chunks
            }
            
        except Exception as e:
            logger.error(f"Error processing question: {e}")
            raise ValueError(f"Error processing your question: {str(e)}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Initialize RAG system
rag_system = RAGSystem()

# Routes
@app.route('/', methods=['GET'])
def health_check():
    return jsonify({
        "message": "PDF RAG System API is running!",
        "status": "healthy"
    })

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Only PDF files are allowed"}), 400
        
        filename = secure_filename(file.filename)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            file.save(tmp_file.name)
            tmp_file_path = tmp_file.name
        
        success = rag_system.process_pdf(tmp_file_path, filename)
        os.unlink(tmp_file_path)
        
        if success:
            return jsonify({
                "message": f"PDF '{filename}' processed successfully",
                "document_name": filename,
                "total_pages": rag_system.total_pages,
                "total_chunks": len(rag_system.chunks)
            })
        else:
            return jsonify({"error": "Failed to process PDF"}), 500
            
    except Exception as e:
        try:
            if 'tmp_file_path' in locals():
                os.unlink(tmp_file_path)
        except:
            pass
        return jsonify({"error": f"Error processing file: {str(e)}"}), 500

@app.route('/ask', methods=['POST'])
def ask_question():
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({"error": "Question is required"}), 400
        
        question = data['question'].strip()
        
        if not question:
            return jsonify({"error": "Question cannot be empty"}), 400
        
        result = rag_system.ask_question(question)
        
        return jsonify({
            "answer": result["answer"],
            "relevant_chunks": result["relevant_chunks"],
            "question": question
        })
        
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Error answering question: {str(e)}"}), 500

@app.route('/status', methods=['GET'])
def get_status():
    return jsonify({
        "has_document": rag_system.index is not None,
        "document_name": rag_system.document_name if rag_system.document_name else None,
        "total_pages": rag_system.total_pages,
        "total_chunks": len(rag_system.chunks)
    })

@app.route('/clear', methods=['DELETE'])
def clear_document():
    rag_system.index = None
    rag_system.chunks = []
    rag_system.metadata = []
    rag_system.total_pages = 0
    rag_system.document_name = ""
    
    return jsonify({"message": "Document cleared successfully"})

if __name__ == '__main__':
    if not os.getenv('GEMINAI_API'):
        print("❌ Error: GEMINAI_API key not found!")
        exit(1)
    
    print("🚀 Starting PDF RAG System Flask API...")
    app.run(debug=True, host='0.0.0.0', port=5000)
