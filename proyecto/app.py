from flask import Flask, request, jsonify, render_template
import pickle
from sklearn.datasets import load_iris
import os

app = Flask(__name__)

# Cargar el modelo y datos de Iris
try:
    with open('../src/iris_model.pkl', 'rb') as file:
        model = pickle.load(file)
    iris = load_iris()
    print("✅ Modelo cargado correctamente")
except Exception as e:
    print(f"❌ Error cargando el modelo: {e}")
    model = None
    iris = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or iris is None:
        return jsonify({'error': 'Modelo no disponible'}), 500
    
    try:
        data = request.get_json()
        features = [
            float(data['sepal_length']),
            float(data['sepal_width']),
            float(data['petal_length']),
            float(data['petal_width'])
        ]
        
        prediction = model.predict([features])
        prediction_proba = model.predict_proba([features])
        
        return jsonify({
            'prediction': int(prediction[0]),
            'species': iris.target_names[prediction[0]],
            'probabilities': prediction_proba[0].tolist()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
