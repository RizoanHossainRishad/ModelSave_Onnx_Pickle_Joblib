

This file includes all the content from the previous sections (**JobLib, Pickle, ONNX**) presented with Markdown formatting, headings, and code blocks ready for direct upload to GitHub.

# ---

**🤖 ML Model Persistence and Deployment Documentation**

This repository documents the standard methods for saving, loading, and deploying machine learning models in Python, focusing on **Scikit-learn** models and the cross-platform **ONNX** format for deployment flexibility.

The examples below utilize a RandomForestClassifier trained on the Iris dataset.

## **Table of Contents**

1. [Model Training Setup](https://www.google.com/search?q=%231-model-training-setup)  
2. [JobLib (Scikit-learn Recommended)](https://www.google.com/search?q=%232-joblib-scikit-learn-recommended)  
3. [Pickle (Standard Python)](https://www.google.com/search?q=%233-pickle-standard-python)  
4. [ONNX (Open Neural Network Exchange)](https://www.google.com/search?q=%234-onnx-open-neural-network-exchange)  
   * [4.1 Scikit-learn Conversion](https://www.google.com/search?q=%2341-scikit-learn-conversion)  
   * [4.2 PyTorch Conversion](https://www.google.com/search?q=%2342-pytorch-conversion)  
   * [4.3 TensorFlow/Keras Conversion](https://www.google.com/search?q=%2343-tensorflowkeras-conversion)  
   * [4.4 ONNX Runtime Prediction](https://www.google.com/search?q=%2344-onnx-runtime-prediction)

## ---

**1\. Model Training Setup**

The initial step involves training a RandomForestClassifier on the Iris dataset.

Python

\# Initial setup for all persistence examples  
from sklearn.ensemble import RandomForestClassifier  
from sklearn.model\_selection import train\_test\_split  
from sklearn.datasets import load\_iris  
import numpy as np  
import pandas as pd

\# Load and train the model  
data \= load\_iris()  
X\_train, X\_test, y\_train, y\_test \= train\_test\_split(data.data, data.target, test\_size=0.2, random\_state=42)  
rf\_model \= RandomForestClassifier(n\_estimators=100, random\_state=42)  
rf\_model.fit(X\_train, y\_train)

print(f"Model trained\! Accuracy: {rf\_model.score(X\_test, y\_test):.2f}")

## **2\. JobLib (Scikit-learn Recommended)**

**JobLib** is the preferred method for persisting Scikit-learn models as it efficiently handles large NumPy arrays, providing better performance than standard pickle.

### **Save and Load**

Python

import joblib

\# \--- Save Model \---  
joblib.dump(rf\_model, 'joblib\_rf\_model.pkl')  
print("Model saved successfully using JobLib\!")

\# \--- Load Model \---  
loaded\_model \= joblib.load('joblib\_rf\_model.pkl')

\# \--- Use Loaded Model \---  
new\_data \= np.array(\[\[5.1, 3.5, 1.4, 0.2\]\])  
prediction \= loaded\_model.predict(new\_data)  
print(f"JobLib Loaded Model Prediction: {prediction}")

## **3\. Pickle (Standard Python)**

**Pickle** is the standard Python serialization module. While functional, it is generally discouraged for large models and should be used with caution due to **security risks** when loading files from untrusted sources.

### **Save and Load**

Python

import pickle

\# \--- Save Model \---  
with open('pickle\_rf\_model.pkl', 'wb') as file:  
    pickle.dump(rf\_model, file)  
print("Model saved successfully using Pickle\!")

\# \--- Load Model \---  
with open('pickle\_rf\_model.pkl', 'rb') as file:  
    loaded\_model \= pickle.load(file)

\# \--- Use Loaded Model \---  
new\_data \= np.array(\[\[5.1, 3.5, 1.4, 0.2\]\])  
prediction \= loaded\_model.predict(new\_data)  
print(f"Pickle Loaded Model Prediction: {prediction}")

## **4\. ONNX (Open Neural Network Exchange)**

**ONNX** is the industry standard for framework-agnostic model deployment, enabling models to run efficiently across different runtimes and hardware (e.g., CPU, GPU, edge devices).

### **4.1 Scikit-learn Conversion**

Requires skl2onnx, onnx, and onnxruntime.

Python

from skl2onnx import convert\_sklearn  
from skl2onnx.common.data\_types import FloatTensorType  
import onnxruntime as rt

\# Define Input Schema: \[None, 4\] means flexible batch size and 4 features  
initial\_type \= \[('float\_input', FloatTensorType(\[None, X\_train.shape\[1\]\]))\]

\# Convert & Save  
onnx\_model \= convert\_sklearn(  
    rf\_model,  
    initial\_types=initial\_type,  
    target\_opset=12 \# Recommended stable opset version  
)  
with open("skl\_random\_forest\_model.onnx", "wb") as f:  
    f.write(onnx\_model.SerializeToString())

print("Scikit-learn ONNX model saved successfully\!")

### **4.2 PyTorch Conversion**

PyTorch supports native ONNX export using torch.onnx.export.

Python

import torch  
import torch.nn as nn

class SimpleNet(nn.Module):  
    def \_\_init\_\_(self):  
        super(SimpleNet, self).\_\_init\_\_()  
        self.fc \= nn.Linear(4, 3) \# Example: 4 features to 3 classes  
    def forward(self, x):  
        return self.fc(x)

model \= SimpleNet()  
model.eval()  
dummy\_input \= torch.randn(1, 4, requires\_grad=True)

\# Export the model  
torch.onnx.export(  
    model,  
    dummy\_input,  
    "pytorch\_iris.onnx",  
    opset\_version=12,  
    dynamic\_axes={'input': {0: 'batch\_size'}}  
)

print("PyTorch model saved to pytorch\_iris.onnx")

### **4.3 TensorFlow/Keras Conversion**

Conversion uses the tf2onnx library. The **Keras Functional API** is highly recommended to avoid graph building errors.

Python

import tensorflow as tf  
import tf2onnx

\# 1\. Define Model using Functional API  
inputs \= tf.keras.Input(shape=(4,), name="input")  
x \= tf.keras.layers.Dense(10, activation='relu')(inputs)  
outputs \= tf.keras.layers.Dense(3, activation='softmax')(x)  
model \= tf.keras.Model(inputs=inputs, outputs=outputs)

\# 2\. Convert to ONNX  
spec \= (tf.TensorSpec((None, 4), tf.float32, name="input"),)

onnx\_model, external\_tensor\_storage \= tf2onnx.convert.from\_keras(  
    model,  
    input\_signature=spec,  
    opset=12,  
    output\_path="keras\_iris.onnx"  
)

print("Keras model successfully saved to keras\_iris.onnx")

### **4.4 ONNX Runtime Prediction**

Regardless of the original framework, all ONNX models are executed using the universal onnxruntime.

Python

import onnxruntime as rt  
import numpy as np

\# Load the model (using the Keras example here)  
model\_filename \= "keras\_iris.onnx"   
sess \= rt.InferenceSession(model\_filename)

\# Get input/output names  
input\_name \= sess.get\_inputs()\[0\].name  
output\_name \= sess.get\_outputs()\[0\].name

\# Prepare data (MUST be np.float32)  
sample\_data \= np.array(\[\[5.1, 3.5, 1.4, 0.2\]\], dtype=np.float32)

\# Run prediction  
result \= sess.run(\[output\_name\], {input\_name: sample\_data})

print(f"\\nONNX Runtime Prediction (Input: {input\_name})")  
print(f"Raw Output Scores: {result\[0\]}")  
