import faiss
import google.generativeai as genai
import PyPDF2
import numpy as np
import pickle
import os 
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Set your Gemini AI API key from environment variable
genai.configure(api_key=os.getenv('GEMINAI_API'))


def get_embedding(text):
    """Get embedding using Gemini AI"""
    try:
        result = genai.embed_content(
            model="models/embedding-001",
            content=text,
            task_type="retrieval_document"
        )
        return result['embedding']
    except Exception as e:
        print(f"Error getting embedding: {e}")
        # Return a zero vector if embedding fails
        return [0.0] * 768  # Gemini embeddings are 768 dimensions


def pdf_to_vectors(pdf_path):
    # Read PDF
    print(f"📄 Reading PDF: {pdf_path}")
    with open(pdf_path, 'rb') as f:
        pdf_reader = PyPDF2.PdfReader(f)
        total_pages = len(pdf_reader.pages)
        
        # Extract text from each page separately
        page_texts = []
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            page_texts.append({
                'text': page_text,
                'page_number': page_num + 1
            })
        
        # Combine all text for chunking
        text = ''.join([p['text'] for p in page_texts])
        
    print(f"📊 Total pages: {total_pages}")
    print(f"📊 Total text length: {len(text):,} characters")
    print(f"📊 Average characters per page: {len(text) // total_pages:,}")
    
    # Create chunks with page tracking
    chunks = []
    chunk_metadata = []
    
    for i in range(0, len(text), 400):
        chunk_text = text[i:i + 500]
        chunks.append(chunk_text)
        
        # Estimate which page this chunk belongs to
        estimated_page = min((i // (len(text) // total_pages)) + 1, total_pages)
        chunk_metadata.append({
            'start_pos': i,
            'estimated_page': estimated_page
        })
    
    print(f"✂️ Created {len(chunks)} chunks")
    
    # Get embeddings from Gemini AI
    print("🔄 Getting embeddings from Gemini AI...")
    embeddings = []
    
    for i, chunk in enumerate(chunks):
        print(f"Processing {i + 1}/{len(chunks)}")
        embedding = get_embedding(chunk)
        embeddings.append(embedding)
    
    # Create FAISS index
    print("🗂️ Creating FAISS index...")
    embeddings = np.array(embeddings)
    
    # Gemini embeddings are 768 dimensions
    index = faiss.IndexFlatIP(768)
    index.add(embeddings.astype('float32'))
    
    # Save to files
    print("💾 Saving to files...")
    faiss.write_index(index, "vectors.index")
    
    with open("chunks.pkl", "wb") as f:
        pickle.dump({
            'chunks': chunks,
            'metadata': chunk_metadata,
            'total_pages': total_pages
        }, f)
    
    print("✅ Vector database created successfully!")
    print(f"📁 Files saved: vectors.index, chunks.pkl")

    print(f"📊 Vector shape: {embeddings.shape}")
    print(f"🔢 Sample vector (first 5 dims): {embeddings[0][:5]}")
    
    return embeddings, chunks


# Usage
if __name__ == "__main__":
    # Check if API key is loaded
    if not os.getenv('GEMINAI_API'):
        print("❌ Error: GEMINAI_API key not found in environment variables!")
        print("🔧 Please make sure you have a .env file with GEMINAI_API=your_api_key")
        exit(1)
    
    # Convert PDF to vectors (run this once)
    pdf_file = "original.pdf"  # Change to your PDF file
    embeddings, chunks = pdf_to_vectors(pdf_file)
    print("\n🎉 Setup complete! Now you can run 'question-vector.py' to chat with your PDF!")
