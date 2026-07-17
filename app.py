from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load Model
model = joblib.load("car_price_model.pkl")

# Load Encoders
fuel_encoder = joblib.load("fuel_encoder.pkl")
seller_encoder = joblib.load("seller_encoder.pkl")
trans_encoder = joblib.load("trans_encoder.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    try:
        # Get data from form
        year = int(request.form['year'])
        present_price = float(request.form['present_price'])
        kms = int(request.form['kms'])

        fuel = request.form['fuel']
        seller = request.form['seller']
        transmission = request.form['transmission']

        owner = int(request.form['owner'])

        # Encode categorical values
        fuel = fuel_encoder.transform([fuel])[0]
        seller = seller_encoder.transform([seller])[0]
        transmission = trans_encoder.transform([transmission])[0]

        # Create DataFrame
        input_data = pd.DataFrame({
            "Year": [year],
            "Present_Price": [present_price],
            "Kms_Driven": [kms],
            "Fuel_Type": [fuel],
            "Seller_Type": [seller],
            "Transmission": [transmission],
            "Owner": [owner]
        })

        # Prediction
        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction=f"Predicted Selling Price: ₹ {prediction:.2f} Lakhs"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Error: {e}"
        )


if __name__ == "__main__":
    print("\nOpen this in your browser: http://127.0.0.1:5000\n")
    app.run(debug=True)