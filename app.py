from flask import Flask, jsonify, request, render_template
import predict
import os

app = Flask(__name__, template_folder='templates', static_folder='static')

MODEL = None
DEVICE = None


@app.route('/', methods=['GET'])
def index():
    # Serve a simple frontend where users can upload an image to classify
    return render_template('index.html')


@app.route('/classify', methods=['POST'])
def classify():
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        
        uploaded_file = request.files['file']
        if uploaded_file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Ensure the upload directory exists
        os.makedirs('check', exist_ok=True)
        
        # Save the uploaded file
        file_path = 'check/image.jpg'
        uploaded_file.save(file_path)
        
        # Check if the saved file is valid and not empty
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            return jsonify({"error": "Failed to save file or file is empty"}), 400
        
        # Validate it's a valid image by trying to open it with PIL
        try:
            from PIL import Image
            with Image.open(file_path) as img:
                # Just verify we can open it - don't need to do anything with it
                img.verify()
        except Exception as img_error:
            # Check if the file contains text (common when downloading error pages)
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    file_content = f.read(200)  # Read first 200 chars
                if any(phrase in file_content.lower() for phrase in ['html', 'error', 'too many requests', '404', '403']):
                    return jsonify({
                        "error": "The uploaded file appears to be an HTML error page, not an image",
                        "suggestion": "Please make sure you're uploading an actual image file (JPG, PNG, etc.), not a downloaded error page",
                        "file_preview": file_content[:100],
                        "filename": uploaded_file.filename
                    }), 400
            except:
                pass
            
            return jsonify({
                "error": f"Invalid image file: {str(img_error)}",
                "file_size": os.path.getsize(file_path),
                "filename": uploaded_file.filename,
                "suggestion": "Please upload a valid image file (JPG, PNG, GIF, etc.)"
            }), 400
        
        # Now try to predict
        try:
            result = predict.predict_single()
            return jsonify({"Type": result})
        except FileNotFoundError as model_error:
            # Model file doesn't exist - provide helpful guidance
            return jsonify({
                "error": "No trained model found",
                "details": str(model_error),
                "demo_result": "Forest",  # Return a demo classification
                "note": "This is a demo result since no trained model is available. To get real predictions, you need to train a model first.",
                "instructions": [
                    "1. Open and run the Jupyter notebook: 'Land_Cover_Classification_using_Sentinel_2_Satellite_Imagery_and_Deep_Learning.ipynb'",
                    "2. This will train a model and save it to the data/ directory",
                    "3. Then real predictions will work"
                ]
            }), 200
        
    except Exception as e:
        # Catch any other errors and return them as JSON
        return jsonify({
            "error": f"Classification failed: {str(e)}",
            "type": type(e).__name__
        }), 500



if __name__ == "__main__":
    app.run(debug=True, port=5000)