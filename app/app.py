from flask import Flask, render_template, request, send_from_directory
import os
import cv2
import numpy as np
from pathlib import Path
import sys
import uuid
from datetime import datetime
from werkzeug.utils import secure_filename
import pydicom
from keras.models import load_model

# Import config
sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL_PATH, TARGET_SIZE, CLASS_LABELS

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm'}
DELETE_AFTER_PROCESSING = False  # Set to True to auto-delete uploaded files

# Load model with custom objects if needed
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
except Exception as e:
    print(f"Error loading model: {e}")
    raise

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_report_id():
    now = datetime.now()
    return f"LC-{now.strftime('%Y%m%d')}-{str(uuid.uuid4())[:8]}"

def preprocess_image(image_path, for_display=False):
    try:
        ext = image_path.rsplit('.', 1)[1].lower()
        
        if ext == 'dcm':
            dcm = pydicom.dcmread(image_path)
            img = dcm.pixel_array
            # Handle different DICOM formats
            if len(img.shape) == 3:
                img = img[0]  # Take first slice if it's a 3D array
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.imread(image_path)
            if img is None:
                return None, None
            
            # Convert to RGB if needed
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if for_display:
            # For display purposes
            display_img = cv2.resize(img, (300, 300))
            return None, display_img
        else:
            # For model prediction
            img = cv2.resize(img, TARGET_SIZE)
            img = img.astype('float32') / 255.0
            img = np.expand_dims(img, axis=0)  # Add batch dimension
            return img, None
            
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None, None

@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'),
                              'favicon.ico', mimetype='image/vnd.microsoft.icon')

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        if 'ct_scan' not in request.files:
            return render_template('index.html', error="No files selected")

        files = request.files.getlist('ct_scan')

        if len(files) == 0:
            return render_template('index.html', error="No files selected")
        if len(files) > 2:
            return render_template('index.html', error="Maximum 2 files allowed")

        valid_files = []
        predictions = []
        display_images = []

        for file in files:
            if file.filename == '' or not allowed_file(file.filename):
                continue

            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(save_path)

            # Process for model prediction
            processed_img, _ = preprocess_image(save_path)
            if processed_img is None:
                continue

            # Process for display
            _, display_img = preprocess_image(save_path, for_display=True)
            if display_img is None:
                continue

            try:
                pred = model.predict(processed_img)[0]
                print(f"Raw predictions: {pred}")  # Debug output
                
                # Ensure predictions are properly scaled
                if np.sum(pred) > 0:
                    pred = pred / np.sum(pred)  # Normalize if needed
                
                result = {cls: round(float(prob) * 100, 2) for cls, prob in zip(CLASS_LABELS, pred)}
                print(f"Processed results: {result}")  # Debug output
                
                # Convert display image to base64
                _, buffer = cv2.imencode('.jpg', display_img)
                display_img_base64 = buffer.tobytes().hex()
                
                valid_files.append({
                    'filename': filename,
                    'result': result,
                    'display_img': display_img_base64
                })
                predictions.append(pred)
                display_images.append(display_img_base64)
            except Exception as e:
                print(f"Prediction error: {e}")
                continue

            if DELETE_AFTER_PROCESSING:
                os.remove(save_path)

        if not valid_files:
            return render_template('index.html', error="No valid files uploaded")

        # Calculate aggregate results
        if len(predictions) > 1:
            avg_pred = np.mean(predictions, axis=0)
            if np.sum(avg_pred) > 0:
                avg_pred = avg_pred / np.sum(avg_pred)  # Normalize
            aggregate_result = {cls: round(float(prob) * 100, 2) for cls, prob in zip(CLASS_LABELS, avg_pred)}
        else:
            aggregate_result = valid_files[0]['result']

        report_id = generate_report_id()
        diagnosis = max(aggregate_result.items(), key=lambda x: x[1])
        
        # Determine risk level based on confidence
        confidence = round(diagnosis[1], 2)
        if diagnosis[0].lower() == 'positive':
            if confidence > 85:
                risk_level = "High"
            elif confidence > 70:
                risk_level = "Medium"
            else:
                risk_level = "Low"
        else:
            if confidence > 90:
                risk_level = "Very Low"
            elif confidence > 80:
                risk_level = "Low"
            else:
                risk_level = "Moderate"

        return render_template('index.html',
                           report_id=report_id,
                           images=valid_files,
                           display_images=display_images,
                           aggregate_result=aggregate_result,
                           diagnosis=diagnosis[0],
                           confidence=confidence,
                           risk_level=risk_level,
                           class_labels=CLASS_LABELS)

    return render_template('index.html')

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(os.path.join(app.root_path, 'static'), filename)

if __name__ == '__main__':
    # Create static directory if it doesn't exist
    os.makedirs(os.path.join(BASE_DIR, 'static'), exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)