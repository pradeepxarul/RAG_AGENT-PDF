import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';

const API_BASE_URL = 'http://localhost:5000';

function App() {
  const [file, setFile] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [isProcessed, setIsProcessed] = useState(false);
  const [documentInfo, setDocumentInfo] = useState(null);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [isAsking, setIsAsking] = useState(false);
  const [chatHistory, setChatHistory] = useState([]);
  const [error, setError] = useState('');

  // Check status on component mount
  useEffect(() => {
    checkStatus();
  }, []);

  const checkStatus = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/status`);
      if (response.data.has_document) {
        setIsProcessed(true);
        setDocumentInfo({
          document_name: response.data.document_name,
          total_pages: response.data.total_pages,
          total_chunks: response.data.total_chunks
        });
      }
    } catch (error) {
      console.error('Error checking status:', error);
    }
  };

  const handleFileSelect = (event) => {
    const selectedFile = event.target.files[0];
    if (selectedFile && selectedFile.type === 'application/pdf') {
      setFile(selectedFile);
      setError('');
    } else {
      setError('Please select a valid PDF file');
      setFile(null);
    }
  };

  const uploadFile = async () => {
    if (!file) return;

    setIsUploading(true);
    setError('');
    
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post(`${API_BASE_URL}/upload`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setIsProcessed(true);
      setDocumentInfo({
        document_name: response.data.document_name,
        total_pages: response.data.total_pages,
        total_chunks: response.data.total_chunks
      });
      setChatHistory([]);
      setAnswer('');
    } catch (error) {
      console.error('Error uploading file:', error);
      setError(error.response?.data?.error || 'Error uploading file. Please try again.');
    } finally {
      setIsUploading(false);
    }
  };

  const askQuestion = async () => {
    if (!question.trim() || !isProcessed) return;

    setIsAsking(true);
    setError('');
    
    try {
      const response = await axios.post(`${API_BASE_URL}/ask`, {
        question: question.trim()
      });

      const newQA = {
        id: Date.now(),
        question: question.trim(),
        answer: response.data.answer,
        relevant_chunks: response.data.relevant_chunks,
        timestamp: new Date().toLocaleTimeString()
      };

      setChatHistory(prev => [...prev, newQA]);
      setAnswer(response.data.answer);
      setQuestion('');
    } catch (error) {
      console.error('Error asking question:', error);
      setError(error.response?.data?.error || 'Error asking question. Please try again.');
    } finally {
      setIsAsking(false);
    }
  };

  const clearDocument = async () => {
    try {
      await axios.delete(`${API_BASE_URL}/clear`);
      setIsProcessed(false);
      setFile(null);
      setDocumentInfo(null);
      setChatHistory([]);
      setAnswer('');
      setError('');
    } catch (error) {
      console.error('Error clearing document:', error);
      setError('Error clearing document');
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      askQuestion();
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🤖 PDF RAG System</h1>
        <p>Upload a PDF and ask questions about its content using AI</p>
      </header>

      <main className="main-content">
        {/* Error Display */}
        {error && (
          <div className="error-message">
            ❌ {error}
          </div>
        )}

        {/* File Upload Section */}
        <div className="upload-section">
          {!isProcessed ? (
            <div className="upload-container">
              <h2>📄 Upload Your PDF</h2>
              <div className="file-input-container">
                <input
                  type="file"
                  accept=".pdf"
                  onChange={handleFileSelect}
                  className="file-input"
                  id="file-upload"
                />
                <label htmlFor="file-upload" className="file-label">
                  {file ? file.name : 'Choose PDF File'}
                </label>
              </div>
              
              {file && (
                <button
                  onClick={uploadFile}
                  disabled={isUploading}
                  className="upload-button"
                >
                  {isUploading ? (
                    <>
                      <span className="spinner"></span>
                      Processing PDF...
                    </>
                  ) : (
                    'Upload & Process'
                  )}
                </button>
              )}
            </div>
          ) : (
            <div className="document-info">
              <h3>✅ Document Loaded</h3>
              <div className="info-grid">
                <div className="info-item">
                  <strong>File:</strong> {documentInfo?.document_name}
                </div>
                <div className="info-item">
                  <strong>Pages:</strong> {documentInfo?.total_pages}
                </div>
                <div className="info-item">
                  <strong>Chunks:</strong> {documentInfo?.total_chunks}
                </div>
              </div>
              <button onClick={clearDocument} className="clear-button">
                Upload New Document
              </button>
            </div>
          )}
        </div>

        {/* Question Section */}
        {isProcessed && (
          <div className="question-section">
            <h2>❓ Ask Questions</h2>
            <div className="question-input-container">
              <textarea
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyPress={handleKeyPress}
                placeholder="Ask a question about your PDF..."
                className="question-input"
                rows="3"
                disabled={isAsking}
              />
              <button
                onClick={askQuestion}
                disabled={!question.trim() || isAsking}
                className="ask-button"
              >
                {isAsking ? (
                  <>
                    <span className="spinner"></span>
                    Thinking...
                  </>
                ) : (
                  'Ask Question'
                )}
              </button>
            </div>
          </div>
        )}

        {/* Chat History */}
        {chatHistory.length > 0 && (
          <div className="chat-history">
            <h2>💬 Conversation History</h2>
            {chatHistory.map((qa) => (
              <div key={qa.id} className="qa-pair">
                <div className="question-bubble">
                  <div className="bubble-header">
                    <strong>Q:</strong>
                    <span className="timestamp">{qa.timestamp}</span>
                  </div>
                  <div className="bubble-content">{qa.question}</div>
                </div>
                <div className="answer-bubble">
                  <div className="bubble-header">
                    <strong>A:</strong>
                    <span className="relevance">
                      Based on {qa.relevant_chunks?.length || 0} relevant chunks
                    </span>
                  </div>
                  <div className="bubble-content">{qa.answer}</div>
                  
                  {/* Relevant Chunks */}
                  {qa.relevant_chunks && qa.relevant_chunks.length > 0 && (
                    <div className="relevant-chunks">
                      <h4>📚 Sources:</h4>
                      {qa.relevant_chunks.map((chunk, index) => (
                        <div key={index} className="chunk-item">
                          <span className="chunk-page">Page {chunk.page_number}</span>
                          <span className="chunk-score">Score: {chunk.similarity_score.toFixed(3)}</span>
                          <p className="chunk-content">{chunk.content}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
