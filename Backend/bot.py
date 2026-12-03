from dotenv import load_dotenv
load_dotenv()
import os
import base64
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify, session
from flask_cors import CORS
from groq import Groq
from huggingface_hub import InferenceClient
from inference_sdk import InferenceHTTPClient

# -----------------------------
# Flask configuration
# -----------------------------

app = Flask(__name__)

app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-secret-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

frontend_url = os.getenv("FRONTEND_URL", "http://localhost:3000")

CORS(
    app,
    resources={r"/*": {"origins": frontend_url}},
    supports_credentials=True
)


# -----------------------------
# API configuration
# -----------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
HF_VISION_MODEL = os.getenv(
    "HF_VISION_MODEL",
    "meta-llama/Llama-3.2-11B-Vision-Instruct"
)

ROBOFLOW_MODEL_ID = os.getenv(
    "ROBOFLOW_MODEL_ID",
    "skin-disease-classification-opfbn/2"
)

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

hf_client = (
    InferenceClient(api_key=HF_TOKEN)
    if HF_TOKEN else None
)

roboflow_client = (
    InferenceHTTPClient(
        api_url="https://classify.roboflow.com",
        api_key=ROBOFLOW_API_KEY
    )
    if ROBOFLOW_API_KEY else None
)


# -----------------------------
# Helper functions
# -----------------------------

def get_conversation():
    """Get conversation history from the Flask session."""
    history = session.get("conversation", [])

    if not isinstance(history, list):
        history = []

    return history[-10:]


def save_conversation(user_message, assistant_message):
    """Save the latest messages in the session."""
    history = get_conversation()

    history.append({
        "role": "user",
        "content": user_message
    })

    history.append({
        "role": "assistant",
        "content": assistant_message
    })

    session["conversation"] = history[-20:]
    session.modified = True


def get_groq_response(text_query):
    """Generate a text response using Groq."""

    if not groq_client:
        raise RuntimeError("GROQ_API_KEY is not configured on the server.")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful health information assistant. "
                "Explain medical topics in simple, clear language. "
                "Do not claim to be a doctor. Do not provide a definitive "
                "diagnosis or prescribe medication. Encourage users to "
                "consult a qualified healthcare professional. "
                "For emergencies, advise seeking immediate medical care."
            )
        }
    ]

    messages.extend(get_conversation())

    messages.append({
        "role": "user",
        "content": text_query
    })

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        max_tokens=700,
        temperature=0.3
    )

    return response.choices[0].message.content


def get_vision_response(image_bytes, text_query):
    """Generate an image-related response using Hugging Face."""

    if not hf_client:
        raise RuntimeError("HF_TOKEN is not configured on the server.")

    try:
        image = Image.open(BytesIO(image_bytes))
        image_format = (image.format or "").lower()

        if image_format not in ["jpeg", "jpg", "png", "webp"]:
            raise ValueError("Only JPG, JPEG, PNG and WEBP images are supported.")

        mime_type = "jpeg" if image_format == "jpg" else image_format

        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        image_url = f"data:image/{mime_type};base64,{base64_image}"

    except (UnidentifiedImageError, OSError):
        raise ValueError("The uploaded file is not a valid image.")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a health information assistant. "
                "Describe visible image features cautiously. "
                "Do not diagnose a disease from an image. "
                "Recommend professional medical evaluation."
            )
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": text_query or "Describe the visible features of this image."
                },
                {
                    "type": "image_url",
                    "image_url": {"url": image_url}
                }
            ]
        }
    ]

    response = hf_client.chat.completions.create(
        model=HF_VISION_MODEL,
        messages=messages,
        max_tokens=500
    )

    return response.choices[0].message.content


def extract_prediction(detections):
    """Handle common Roboflow classification response formats."""

    if not isinstance(detections, dict):
        raise ValueError("Invalid response from the image classification service.")

    predictions = detections.get("predictions")

    if isinstance(predictions, list) and predictions:
        best = max(
            predictions,
            key=lambda item: float(item.get("confidence", 0))
        )

        class_name = best.get("class") or best.get("class_name")
        confidence = float(best.get("confidence", 0))

    elif isinstance(predictions, dict) and predictions:
        best_class = max(
            predictions,
            key=lambda key: float(
                predictions[key].get("confidence", 0)
            )
        )

        class_name = best_class
        confidence = float(
            predictions[best_class].get("confidence", 0)
        )

    else:
        raise ValueError("No classification predictions were returned.")

    if not class_name:
        raise ValueError("Could not identify the predicted class.")

    return str(class_name), confidence


# -----------------------------
# Text chatbot endpoint
# -----------------------------

@app.route("/bot", methods=["POST"])
def interact_with_bot():

    try:
        user_input = (
            request.form.get("text")
            or (request.get_json(silent=True) or {}).get("text")
        )

        if not user_input or not user_input.strip():
            return jsonify({
                "error": "Please enter a message."
            }), 400

        user_input = user_input.strip()

        response = get_groq_response(user_input)

        save_conversation(user_input, response)

        return jsonify({
            "response": response
        }), 200

    except RuntimeError as error:
        return jsonify({"error": str(error)}), 503

    except Exception as error:
        app.logger.exception("Text chatbot error")

        return jsonify({
            "error": "The chatbot could not process your message. Please try again."
        }), 502


# -----------------------------
# Image chatbot endpoint
# -----------------------------

@app.route("/botimg", methods=["POST"])
def interact_with_bot_img():

    try:
        image_file = request.files.get("image")
        user_input = request.form.get("text", "").strip()

        if not image_file:
            return jsonify({
                "error": "Please upload an image."
            }), 400

        if not roboflow_client:
            return jsonify({
                "error": "ROBOFLOW_API_KEY is not configured."
            }), 503

        image_bytes = image_file.read()

        if not image_bytes:
            return jsonify({
                "error": "The uploaded image is empty."
            }), 400

        try:
            image = Image.open(BytesIO(image_bytes))
            image.verify()
        except (UnidentifiedImageError, OSError):
            return jsonify({
                "error": "Invalid image. Upload a JPG, PNG or WEBP image."
            }), 400

        image_array = np.frombuffer(image_bytes, np.uint8)
        image_np = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image_np is None:
            return jsonify({
                "error": "Unable to read the uploaded image."
            }), 400

        # Run Roboflow classification
        detections = roboflow_client.infer(
            image_np,
            model_id=ROBOFLOW_MODEL_ID
        )

        app.logger.info("Roboflow classification completed.")

        class_name, confidence = extract_prediction(detections)
        accuracy = confidence * 100 if confidence <= 1 else confidence

        # Draw the prediction label
        label = f"{class_name} ({accuracy:.2f}%)"

        cv2.putText(
            image_np,
            label,
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Convert processed image to Base64
        success, encoded_image = cv2.imencode(".jpg", image_np)

        if not success:
            raise RuntimeError("Could not process the uploaded image.")

        predicted_image_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        # Generate explanation using Groq
        prompt = (
            f"The image classification model returned: {class_name}. "
            f"Confidence: {accuracy:.2f}%. "
            f"The user also asked: {user_input or 'Explain the result.'} "
            "Explain what this classification may mean, possible symptoms "
            "and general prevention information. Clearly explain that "
            "an AI image classification is not a medical diagnosis."
        )

        result = get_groq_response(prompt)

        save_conversation(
            user_input or "Uploaded an image for analysis.",
            result
        )

        return jsonify({
            "image_data": predicted_image_base64,
            "class_name": class_name,
            "accuracy": accuracy,
            "result": result
        }), 200

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    except RuntimeError as error:
        return jsonify({
            "error": str(error)
        }), 503

    except Exception as error:
        app.logger.exception("Image chatbot error")

        return jsonify({
            "error": "Image analysis failed. Please try again."
        }), 502


# -----------------------------
# Health check endpoint
# -----------------------------

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "running",
        "application": "MEDI_BOT API",
        "text_endpoint": "/bot",
        "image_endpoint": "/botimg"
    }), 200


# -----------------------------
# Start server
# -----------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5001)),
        debug=False
    )
