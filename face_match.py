import cv2
import face_recognition
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)

def extract_face(image_path):
    """Extracts the largest face from the ID card image."""
    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(image)

    if not face_locations:
        return None

    top, right, bottom, left = face_locations[0]  # First detected face
    face_image = image[top:bottom, left:right]
    return face_image

@app.route('/match-face', methods=['POST'])
def match_face():
    try:
        # Load and extract face from ID card
        id_image_path = "id_card.jpg"
        request.files['id_image'].save(id_image_path)
        extracted_face = extract_face(id_image_path)
        
        if extracted_face is None:
            return jsonify({'error': 'No face detected in ID card'})

        known_encoding = face_recognition.face_encodings(extracted_face)
        if not known_encoding:
            return jsonify({'error': 'Failed to extract face encoding from ID'})

        # Load and encode live selfie
        selfie_path = "selfie.jpg"
        request.files['selfie'].save(selfie_path)
        selfie_image = face_recognition.load_image_file(selfie_path)
        selfie_encoding = face_recognition.face_encodings(selfie_image)

        if not selfie_encoding:
            return jsonify({'error': 'No face detected in live selfie'})

        # Compare faces
        match = face_recognition.compare_faces([known_encoding[0]], selfie_encoding[0])[0]
        confidence = np.linalg.norm(known_encoding[0] - selfie_encoding[0])  # Distance metric

        return jsonify({'match': match, 'confidence': float(confidence)})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
