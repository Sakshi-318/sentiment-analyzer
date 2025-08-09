from flask import Flask, request, jsonify, render_template
from transformers import pipeline
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Initialize the sentiment analysis pipeline
# This will download the model on first run
try:
    logger.info("Loading sentiment analysis model...")
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        tokenizer="distilbert-base-uncased-finetuned-sst-2-english"
    )
    logger.info("Model loaded successfully!")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    sentiment_pipeline = None

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
    """Analyze sentiment of the provided text"""
    try:
        # Check if model is loaded
        if sentiment_pipeline is None:
            return jsonify({'error': 'Sentiment analysis model not loaded'}), 500
        
        # Get text from request
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data['text'].strip()
        if not text:
            return jsonify({'error': 'Empty text provided'}), 400
        
        # Perform sentiment analysis
        logger.info(f"Analyzing text: {text[:50]}...")
        results = sentiment_pipeline(text)
        
        # Extract result
        result = results[0]
        sentiment = result['label']
        confidence = result['score']
        
        logger.info(f"Result: {sentiment} (confidence: {confidence:.3f})")
        
        return jsonify({
            'sentiment': sentiment,
            'confidence': confidence,
            'text': text
        })
        
    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': sentiment_pipeline is not None
    })

if __name__ == '__main__':
    print("🚀 Starting Sentiment Analyzer...")
    print("📊 Using model: distilbert-base-uncased-finetuned-sst-2-english")
    print("🌐 Access the app at: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)