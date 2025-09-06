import faiss
import google.generativeai as genai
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
            task_type="retrieval_query"
        )
        return result['embedding']
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return [0.0] * 768


def ask_question(question):
    # Check if vector files exist
    if not os.path.exists("vectors.index") or not os.path.exists("chunks.pkl"):
        print("❌ Error: Vector database not found!")
        print("🔧 Please run 'pdf-vector.py' first to create the database.")
        return None
    
    try:
        # Load saved data
        index = faiss.read_index("vectors.index")
        with open("chunks.pkl", "rb") as f:
            data = pickle.load(f)
            chunks = data['chunks']
            metadata = data['metadata']
            total_pages = data['total_pages']
        
        # Get question embedding
        query_embedding = get_embedding(question)
        query_vector = np.array(query_embedding).reshape(1, -1)
        
        # Search similar chunks
        scores, indices = index.search(query_vector.astype('float32'), 3)
        
        # Show similarity scores and page info for debugging
        print(f"🔍 Found {len(indices[0])} relevant chunks:")
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            page_num = metadata[idx]['estimated_page']
            print(f"   Chunk {i + 1}: Score {score:.3f} (≈Page {page_num})")
        
        # Build context with page information
        context_parts = []
        for idx in indices[0]:
            chunk_text = chunks[idx]
            page_num = metadata[idx]['estimated_page']
            context_parts.append(f"[Page {page_num}]: {chunk_text}")
        
        context = '\n\n'.join(context_parts)
        
        # Get answer from Gemini AI with page context
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""You are answering questions about a {total_pages}-page document. When providing answers, mention page numbers when relevant.

Context from the document:
{context}

Question: {question}

Answer based on the context:"""
        
        response = model.generate_content(prompt)
        return response.text
        
    except Exception as e:
        print(f"❌ Error processing question: {str(e)}")
        return None


def main():
    # Check if API key is loaded
    if not os.getenv('GEMINAI_API'):
        print("❌ Error: GEMINAI_API key not found in environment variables!")
        print("🔧 Please make sure you have a .env file with GEMINAI_API=your_api_key")
        return
    
    # Check if database exists
    if not os.path.exists("vectors.index") or not os.path.exists("chunks.pkl"):
        print("❌ Vector database not found!")
        print("🔧 Please run 'pdf-vector.py' first to create the database.")
        print("📋 Steps:")
        print("   1. Run: python pdf-vector.py")
        print("   2. Then run: python question-vector.py")
        return
    
    # Load database info
    try:
        index = faiss.read_index("vectors.index")
        with open("chunks.pkl", "rb") as f:
            data = pickle.load(f)
            chunks = data['chunks']
            total_pages = data['total_pages']
        
        print(f"✅ Database loaded: {len(chunks)} chunks from {total_pages} pages")
    except Exception as e:
        print(f"❌ Error loading database: {str(e)}")
        return
    
    # Interactive question loop
    print("\n" + "=" * 60)
    print("🤖 RAG System Ready! Ask me questions about your PDF")
    print("💡 Type 'bye', 'quit', 'exit', or 'q' to exit")
    print("🔢 Type 'info' to see database statistics")
    print("=" * 60)
    
    while True:
        question = input("\n❓ Your question: ").strip()
        
        # Check for exit commands
        if question.lower() in ['bye', 'quit', 'exit', 'q']:
            print("👋 Goodbye! Thanks for using the RAG system!")
            break
        
        # Show database info
        if question.lower() == 'info':
            print(f"📊 Database Info:")
            print(f"   • Total pages: {total_pages}")
            print(f"   • Total chunks: {len(chunks)}")
            print(f"   • Vector dimensions: 768")
            print(f"   • Average chunks per page: {len(chunks) / total_pages:.1f}")
            print(f"   • Sample chunk: {chunks[0][:100]}...")
            continue
        
        # Skip empty questions
        if not question:
            print("⚠️  Please enter a question!")
            continue
        
        print("🔍 Searching and generating answer...")
        answer = ask_question(question)
        
        if answer:
            print(f"🤖 Answer: {answer}")
        else:
            print("❌ Sorry, I couldn't generate an answer. Please try a different question.")


if __name__ == "__main__":
    main()
