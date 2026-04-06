from flask import Flask,render_template,request,jsonify
import joblib
import os
import pandas as pd


app=Flask(__name__)

#Load model
model_path = os.path.join("models","model.pkl")
model=joblib.load(model_path)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict",methods=["POST"])
def predict():
    data=request.get_json()
    X_pred = pd.DataFrame([data])
    res=round(model.predict(X_pred)[0],2)
    return jsonify({"range_km":res})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)