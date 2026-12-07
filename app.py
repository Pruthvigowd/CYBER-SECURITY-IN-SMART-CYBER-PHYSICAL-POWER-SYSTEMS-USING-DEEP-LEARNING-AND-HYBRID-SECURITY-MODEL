import os
import io
import re
import sqlite3
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_file, redirect, url_for
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ---- config (must match training) ----
WINDOW = 30
STRIDE = 5
NUM_PMUS = 7
FEATURES = ['phase_angle','rms_voltage','active_power','reactive_power']  # 4
N_FEATURES_ORIG = NUM_PMUS * len(FEATURES)  # 28
# -------------------------------------

# Load model and normalizer (mean,std were saved from df_with_deriv in your notebook)
MODEL_PATH = "Models/PSCAD/cnn_lstm_model.h5"
NORM_PATH = "Models/PSCAD/norm_params.pkl"
PREDICTED_CSV_PATH = "uploads/predicted_windows.csv"
os.makedirs("uploads", exist_ok=True)

model = load_model(MODEL_PATH)
mean, std = joblib.load(NORM_PATH)   # mean/std should be length 56 (28 original + 28 derivatives)
mean = mean.values if hasattr(mean, "values") else np.array(mean)
std = std.values if hasattr(std, "values") else np.array(std)

# sanity check
if mean.shape[0] != N_FEATURES_ORIG * 2:
    raise RuntimeError(f"Normalizer length ({mean.shape[0]}) != expected 56 (28 original + 28 deriv).")

def add_derivative_features(df_orig):
    """Given df with 28 original columns, add derivative columns to produce 56 columns."""
    df_deriv = df_orig.diff().fillna(0)
    df_deriv.columns = [c + "_deriv" for c in df_orig.columns]
    df_out = pd.concat([df_orig, df_deriv], axis=1)
    return df_out

def sliding_windows(arr, window_size=WINDOW, stride=STRIDE):
    """arr shape: (timesteps, n_features). returns windows shape: (n_windows, window_size, n_features)."""
    windows = []
    for start in range(0, arr.shape[0] - window_size + 1, stride):
        windows.append(arr[start:start+window_size])
    if len(windows) == 0:
        return np.zeros((0, window_size, arr.shape[1]))
    return np.stack(windows)



@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return render_template('index.html', result="No file uploaded!", tables=None, download=False)
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', result="No file selected!", tables=None, download=False)

        df = pd.read_csv(file)

        if df.shape[1] != N_FEATURES_ORIG:
            return render_template('index.html', 
                                   result=f"CSV has {df.shape[1]} columns but expected {N_FEATURES_ORIG}.",
                                   tables=None, download=False)

        expected_cols = [f"PMU{p+1}_{f}" for p in range(NUM_PMUS) for f in FEATURES]
        if set(expected_cols).issubset(set(df.columns)):
            df = df[expected_cols]

        # Add derivative features (28 -> 56)
        df_full = add_derivative_features(df)
        arr = (df_full.values - mean) / (std + 1e-12)

        # Create sliding windows
        windows = sliding_windows(arr, window_size=WINDOW, stride=STRIDE)
        if windows.shape[0] == 0:
            return render_template('index.html', result="File too short for sliding windows.", tables=None, download=False)

        # Predict each window
        X_flat = windows.reshape((windows.shape[0], windows.shape[1]*windows.shape[2]))
        X_model = X_flat.reshape((X_flat.shape[0], X_flat.shape[1], 1))
        preds = model.predict(X_model, verbose=0)
        pred_classes = np.argmax(preds, axis=1)

        # Map window predictions to each row using majority vote
        row_votes = [[] for _ in range(len(df))]
        for i, cls in enumerate(pred_classes):
            start_idx = i * STRIDE
            end_idx = start_idx + WINDOW
            end_idx = min(end_idx, len(df))
            for j in range(start_idx, end_idx):
                row_votes[j].append(cls)

        row_labels = []
        for votes in row_votes:
            if len(votes) == 0:
                row_labels.append(0)  # default to No Attack
            else:
                row_labels.append(int(np.round(np.mean(votes))))  # majority vote

        df_out = df.copy()
        df_out['Predicted_Label'] = ['No Attack' if x==0 else 'Attack Detected' for x in row_labels]

        # Save CSV
        df_out.to_csv(PREDICTED_CSV_PATH, index=False)
        
        # Calculate statistics
        total_records = len(df_out)
        safe_records = len(df_out[df_out['Predicted_Label'] == 'No Attack'])
        threat_records = len(df_out[df_out['Predicted_Label'] == 'Attack Detected'])
        threat_percentage = round((threat_records / total_records) * 100, 2) if total_records > 0 else 0

        return render_template('result1.html', 
                             results_data=df_out,  # Show all records
                             total_records=total_records,
                             safe_records=safe_records,
                             threat_records=threat_records,
                             threat_percentage=threat_percentage)

    except Exception as e:
        return render_template('index.html', result=f"Error: {str(e)}", tables=None, download=False)


@app.route('/download')
def download():
    return send_file(PREDICTED_CSV_PATH, as_attachment=True)

scaler = joblib.load('Models/Cyber_threat/scaler.sav')
cnn_lstm_model = load_model('Models/Cyber_threat/cnn_lstm_model.h5')
labels = ['Injection Attack', 'MITM', 'Replay Attack', 'Spoofing Attack']

@app.route('/predict2', methods=['POST'])
def predict2():
    # Get input features from form
    features = [float(x) for x in request.form.values()]
    
    # Scale the input features
    scaled_features = scaler.transform([features])
    
    # Reshape for CNN+LSTM model
    scaled_features_cnn = scaled_features.reshape((-1, scaled_features.shape[1], 1))
    
    # Make prediction
    prediction = cnn_lstm_model.predict(scaled_features_cnn)
    
    # Get the predicted class and confidence score
    predicted_class = np.argmax(prediction, axis=1)[0]
    confidence_score = float(np.max(prediction) * 100)
    
    # Return the result
    return render_template('result2.html', 
                         prediction=labels[predicted_class],
                         confidence_score=confidence_score,
                         predicted_class=predicted_class)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")

@app.route('/')
def index():
	return render_template('index.html')

@app.route('/home')
def home():
	return render_template('home.html')

@app.route('/home1')
def home1():
	return render_template('home1.html')

@app.route('/home2')
def home2():
	return render_template('home2.html')

@app.route("/graph1")
def graph1():
    return render_template("graph1.html")

@app.route("/graph2")
def graph2():
    return render_template("graph2.html")

@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')

if __name__ == '__main__':
    app.run(debug=True)
