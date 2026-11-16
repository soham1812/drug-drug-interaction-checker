"""
Flask application factory and routes.
"""
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from src.services.predictor import predictor
from src.config.config import BASE_DIR

def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / 'templates'),
        static_folder=str(BASE_DIR / 'static')
    )
    CORS(app)

    @app.route('/')
    def home():
        return render_template('home.html')

    @app.route('/index')
    def index():
        return render_template('index.html')

    @app.route('/library')
    def library():
        return render_template('library.html')

    @app.route('/about')
    def about():
        return render_template('about.html')

    @app.route('/health', methods=['GET'])
    def health_check():
        return jsonify({
            'status': 'healthy',
            'service': 'Drug-Drug Interaction Checker',
            'version': '1.0.0'
        }), 200

    @app.route('/predict', methods=['POST'])
    def predict():
        try:
            data = request.get_json(force=True)
            if not data or 'drug1' not in data or 'drug2' not in data:
                return jsonify({'error': 'Invalid request payload. Must include drug1 and drug2'}), 400

            result = predictor.predict(data['drug1'], data['drug2'])
            return jsonify(result), 200
        except KeyError as ke:
            return jsonify({'error': f'Missing required parameter: {str(ke)}'}), 400
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return app
