from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import os
from attack_predictor import AttackPredictor
import logging

app = Flask(__name__)

# --- Create a logger ---
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create a file handler to log to a file named 'app.log'
file_handler = logging.FileHandler('app.log')
file_handler.setLevel(logging.INFO)

# Create a formatter and set it for the file handler
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)

# Add the file handler to the logger
logger.addHandler(file_handler)


# --- Create a dedicated upload folder ---
# This is more secure than using a public /tmp directory
UPLOAD_FOLDER = os.path.join(app.instance_path, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --- Create an instance of the AttackPredictor class ---
# UPDATE: Pass both the model and the scaler paths
try:
    predictor = AttackPredictor('rf_model.pkl', 'scaler.pkl')
    logger.info("Model and scaler loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load model or scaler: {e}")
    predictor = None


@app.route('/predict', methods=['POST'])
def predict():
    if predictor is None:
        logger.error("Predictor not initialized. Cannot process request.")
        return jsonify({'error': 'Server error: Model not loaded.'}), 500
        
    try:
        if 'file' not in request.files:
            logger.error('No file part in the request.')
            return jsonify({'error': 'No file part in the request.'}), 400

        file = request.files['file']

        if file.filename == '':
            logger.error('No file selected.')
            return jsonify({'error': 'No file selected.'}), 400

        if file and (file.filename.endswith('.log') or file.filename.endswith('.csv')):
            filename = secure_filename(file.filename)
            file_path = os.path.join(UPLOAD_FOLDER, filename)

            try:
                file.save(file_path)
                logger.info(f'File uploaded: {filename}')

                result_df = predictor.run_pipeline(file_path)

                if result_df is not None:
                    # Convert the entire DataFrame to an HTML table string
                    # This provides the full context for each prediction on the results page
                    result_table_html = result_df.to_html(classes='styled-table', index=False, escape=False)
                    logger.info(f'Successfully generated predictions for {filename}')
                    
                    # Pass this HTML table to the template
                    return render_template('result.html', table=result_table_html)
                else:
                    logger.error('Failed to process the log file.')
                    return jsonify({'error': 'Failed to process the log file.'}), 500

            finally:
                # Clean up the uploaded file after processing
                if os.path.exists(file_path):
                    os.remove(file_path)
                    logger.info(f'File removed: {filename}')
        else:
            logger.error('Invalid file format. Please upload a .log or .csv file.')
            return jsonify({'error': 'Invalid file format. Please upload a .log or .csv file.'}), 400

    except Exception as e:
        logger.error(f'An unexpected error occurred in /predict: {e}')
        return jsonify({'error': 'An internal server error occurred.'}), 500

@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
