from flask import Flask, render_template, request
import sqlite3
import json
import pickle

app = Flask(__name__)

# ---------------- HOME ---------------- #
@app.route('/')
def home():
    return render_template("index.html")

# ---------------- CONTACT ---------------- #
@app.route('/contact', methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        country = request.form.get("country")
        state = request.form.get("state")
        message = request.form.get("message")

        try:
            conn = sqlite3.connect("contactus.db")
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO CONTACT (name, email, country, state, message)
                VALUES (?, ?, ?, ?, ?)
            """, (name, email, country, state, message))
            conn.commit()
            conn.close()
            return render_template("message.html")
        except Exception as e:
            print(e)
            return "Database Error"

    return render_template("contactus.html")

# ---------------- PREDICTION ---------------- #
@app.route('/check', methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        try:
            # -------- Get Inputs -------- #
            year = int(request.form.get("year"))
            kms = int(request.form.get("kms_driven"))
            make = request.form.get("make")
            model_name = request.form.get("model")
            fuel = request.form.get("fuel")
            city = request.form.get("registration_city")
            docs = request.form.get("car_documents")
            assembly = request.form.get("assembly")
            transmission = request.form.get("transmission")

            # -------- Load Encoders -------- #
            with open("encdata.json", "r") as f:
                enc = json.load(f)

            features = [[
                year,
                kms,
                enc["Make"][make],
                enc["Model"][model_name],
                enc["Fuel"][fuel],
                enc["Registration city"][city],
                enc["Car documents"][docs],
                enc["Assembly"][assembly],
                enc["Transmission"][transmission]
            ]]

            # -------- Load Model -------- #
            with open("model.pickle", "rb") as f:
                model = pickle.load(f)

            price = int(model.predict(features)[0])

            # Optional confidence range
            low = int(price * 0.9)
            high = int(price * 1.1)

            return render_template(
                "result.html",
                car_price=f"₹ {price:,}",
                low=low,
                high=high
            )

        except Exception as e:
            print("Prediction Error:", e)
            return "Prediction Failed"

    return render_template("predict.html")

# ---------------- RUN ---------------- #
if __name__ == "__main__":
    app.run(debug=True, port=5500)
