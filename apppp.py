#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug  5 15:22:13 2025

@author: Vampire
"""

from flask import Flask, request, jsonify
import numpy as np
from sklearn.linear_model import LogisticRegression
import pickle
import os

app = Flask(__name__)

MODEL_FILE = 'model.pkl'

# تدريب نموذج بسيط إذا لم يكن موجودًا
def train_model():
    # بيانات تدريب وهمية (كل صف = زيارة مريض مع 10 ميزات)
    X = np.array([
        [120, 80, 20, 85, 30, 0.5, 40, 2, 180, 75],
        [130, 85, 22, 90, 28, 0.4, 35, 1, 190, 70],
        [110, 78, 18, 80, 32, 0.6, 42, 3, 185, 78],
        [140, 90, 25, 95, 29, 0.3, 38, 2, 200, 72],
        [115, 82, 19, 87, 31, 0.55, 41, 2, 182, 76]
    ])

    y = np.array([1, 0, 1, 0, 1])  # 1 = مريض سكري, 0 = سليم

    model = LogisticRegression()
    model.fit(X, y)

    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)

    return model

# تحميل النموذج أو تدريبه
if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
else:
    model = train_model()

@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    data = request.json
    visits = data.get('visits', [])

    if not visits:
        return jsonify({"error": "لا توجد زيارات"}), 400

    try:
        # تحويل البيانات إلى مصفوفة numpy
        input_data = np.array([
            [
                v['Glucose'], v['BloodPressure'], v['SkinThickness'], v['Insulin'], v['BMI'],
                v['DiabetesPedigreeFunction'], v['Age'], v['Pregnancies'], v['Cholesterol'], v['HeartRate']
            ] for v in visits
        ])

        # حساب المتوسط عبر الزيارات
        avg_features = np.mean(input_data, axis=0).reshape(1, -1)

        # التنبؤ بالتصنيف والاحتمالية
        prediction = model.predict(avg_features)[0]
        probability = model.predict_proba(avg_features)[0][1]

        return jsonify({
            "prediction": "مريض" if prediction == 1 else "سليم",
            "probability": f"{probability:.2f}"
        })

    except Exception as e:
        return jsonify({"error": f"خطأ في معالجة البيانات: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5050, debug=True)
