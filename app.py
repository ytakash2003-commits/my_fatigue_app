import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template, flash, redirect, url_for, make_response
import os

# --- CONFIGURATION ---
MODEL_FILENAME = 'EEG_fatigue_logreg.pkl'
model = None  # Global model variable

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)  # Needed for flash messages

# --- MODEL LOADING ---
try:
    model = joblib.load(MODEL_FILENAME)
    print(f"✅ Model '{MODEL_FILENAME}' loaded successfully.")
except FileNotFoundError:
    print(f"🛑 Model file '{MODEL_FILENAME}' not found!")
except Exception as e:
    print(f"🛑 Error loading model: {e}")

# --- ROUTES ---

@app.route('/', methods=['GET'])
def index():
    """Load UI page."""
    return render_template('index.html')

@app.route('/web_predict', methods=['POST'])
def web_predict():
    """Web form prediction."""
    try:
        ratio_str = request.form.get('alpha_beta_ratio')

        if not ratio_str:
            flash('Please enter Alpha/Beta Ratio.', 'error')
            return redirect(url_for('index'))

        ratio = float(ratio_str)

        prediction, probability = run_prediction(ratio)
        status_text = "Fatigued (1)" if prediction == 1 else "Alert (0)"

        flash(f"Prediction: {status_text} | Fatigue Probability: {probability:.2%}", 'success')

    except ValueError:
        flash(f'"{ratio_str}" is not a valid number.', 'error')
    except Exception as e:
        flash(f'Error occurred: {e}', 'error')

    return redirect(url_for('index'))

@app.route('/predict', methods=['POST'])
def predict_fatigue():
    """API endpoint for ESP32."""
    if model is None:
        return make_response(jsonify({'error': 'Model not loaded on server.'}), 503)

    try:
        data = request.get_json(force=True)
        ratio = data.get('alpha_beta_ratio')

        if ratio is None:
            return make_response(jsonify({'error': 'Missing "alpha_beta_ratio"'}), 400)

        ratio = float(ratio)

        prediction, probability = run_prediction(ratio)
        status_text = "Fatigued (1)" if prediction == 1 else "Alert (0)"

        return jsonify({
            'prediction_class': prediction,
            'prediction_status': status_text,
            'probability_fatigued': round(probability, 4),
            'ratio_received': ratio
        })

    except ValueError:
        return make_response(jsonify({'error': 'alpha_beta_ratio must be numeric'}), 400)
    except Exception as e:
        return make_response(jsonify({'error': f'Prediction failed: {e}'}), 500)

@app.route('/status', methods=['GET'])
def status():
    """Health check."""
    return jsonify({
        'status': 'online',
        'model_loaded': model is not None
    })

# --- HELPER FUNCTION ---
def run_prediction(ratio_value):
    """Run model prediction."""
    input_array = np.array([[ratio_value]])
    prob = model.predict_proba(input_array)[0][1]
    pred = int(model.predict(input_array)[0])
    return pred, prob

# --- RUN ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
