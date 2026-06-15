from flask import (Flask, request, jsonify, render_template)
import os
import joblib

print("CUrrent Directory:", os.getcwd())
app = Flask(__name__)

# load trained model
model = joblib.load("prophet_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/forecast", methods = ["POST"])
def forecast():
    data = request.get_json()
    days = int(data["days"])
    future = model.make_future_dataframe(periods= days)

    forecast = model.predict(future)

    result = forecast.tail(days)[[
        "ds","yhat", "yhat_lower","yhat_upper"
    ]]

    result["ds"] = result["ds"].astype(str)

    return jsonify(result.to_dict(orient = "records"))


if __name__ == "__main__":
    app.run(debug= True)