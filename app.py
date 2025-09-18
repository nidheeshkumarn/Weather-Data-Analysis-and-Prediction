import awsgi
from flask import Flask, request, render_template
import numpy as np
import joblib

# Initialize the Flask application
app = Flask(__name__)

# Load the pre-trained model and label encoder
model = joblib.load("C:/Users/MEDIDI/Desktop/aws project/models/weather_logistic_model.pkl")
label_encoder = joblib.load("C:/Users/MEDIDI/Desktop/aws project/models/label_encoder.pkl")

# Home route to display the web form
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route to handle form submission and make predictions
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get the input values from the form
        precipitation = float(request.form["precipitation"])
        temp_max = float(request.form["temp_max"])
        temp_min = float(request.form["temp_min"])
        
        # Prepare input data for prediction
        input_data = np.array([[precipitation, temp_max, temp_min]])
        prediction_encoded = model.predict(input_data)
        
        # Decode the prediction to get the weather condition
        prediction = label_encoder.inverse_transform(prediction_encoded)[0]
        
        return render_template("index.html", prediction=prediction)
    except Exception as e:
        # If there's an error, show the error message on the webpage
        return render_template("index.html", prediction=f"Error: {str(e)}")

# Run the app
if __name__ == "__main__":
    app.run(debug=True)
