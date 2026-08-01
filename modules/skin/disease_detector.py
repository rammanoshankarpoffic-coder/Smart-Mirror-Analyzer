import numpy as np
import cv2

try:
    # Standalone Keras 3 package (bundled dependency of tensorflow==2.16+).
    # Importing it directly avoids relying on tensorflow's lazy `tf.keras`
    # attribute, which breaks with an
    # "AttributeError: module 'tensorflow' has no attribute 'keras'"
    # if a mismatched/newer `keras` package is already installed
    # alongside tensorflow==2.16.1.
    import keras
except ImportError:
    import tensorflow as tf
    keras = tf.keras

CLASSES = {
    0: 'Actinic Keratosis (AK)',
    1: 'Basal Cell Carcinoma (BCC)',
    2: 'Benign Keratosis (BKL)',
    3: 'Dermatofibroma (DF)',
    4: 'Melanoma (MEL)',
    5: 'Nevus (NV)',
    6: 'Squamous Cell Carcinoma (SCC)',
    7: 'Vascular Lesion (VASC)'
}

URGENT = [1, 4, 6]


class SkinDiseaseDetector:
    def __init__(self, model_path):
        print("Loading skin disease model...")

        self.model = keras.models.load_model(
            model_path,
            compile=False
        )

        print("Model loaded!")
        print("Model Input Shape:", self.model.input_shape)

    def predict(self, image):
        # Resize image to the model's expected input size
        img = cv2.resize(image, (300, 300))

        # Convert BGR (OpenCV) to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Normalize pixel values
        img = img.astype(np.float32) / 255.0

        # Add batch dimension
        img = np.expand_dims(img, axis=0)

        # Debug: Print image shape
        print("Image Shape:", img.shape)

        # Predict
        predictions = self.model.predict(img, verbose=0)[0]

        # Get prediction
        class_id = np.argmax(predictions)
        confidence = float(predictions[class_id]) * 100

        disease = CLASSES[class_id]
        is_urgent = class_id in URGENT

        return {
            "disease": disease,
            "confidence": round(confidence, 2),
            "urgent": is_urgent,
            "all_scores": {
                CLASSES[i]: round(float(predictions[i]) * 100, 2)
                for i in range(len(CLASSES))
            }
        }
