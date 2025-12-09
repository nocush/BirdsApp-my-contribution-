import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


model = tf.keras.models.load_model("model.h5")  

df = pd.read_pickle('./../dataset/dataframe_386_classes.pkl')  

mean = np.mean(np.stack(df["mel_spec"].values)) 
std = np.std(np.stack(df["mel_spec"].values))    

def preprocess_data(data_x, data_y):
    data_x = (data_x - mean) / std
    data_x = data_x[..., np.newaxis]  
    return data_x, data_y

def evaluate_model(test_x, test_y):
    pred_probs = model.predict(test_x) 
    pred_y = np.argmax(pred_probs, axis=1)  
    
    accuracy = accuracy_score(test_y, pred_y)
    print(f"Test Accuracy: {accuracy:.4f}")

num_runs = 6  # Number of times to split the dataset and evaluate
test_size = 0.2  # Proportion of data to use for testing

for run in range(num_runs):
    print(f"\n### Run {run + 1}/{num_runs} ###")
    
    train_x, test_x, train_y, test_y = train_test_split(
        np.stack(df["mel_spec"].values), 
        df["class"].values, 
        test_size=test_size, 
        stratify=df["class"].values,
        random_state=run
    )
    
    test_x, test_y = preprocess_data(test_x, test_y)
    
    evaluate_model(test_x, test_y)