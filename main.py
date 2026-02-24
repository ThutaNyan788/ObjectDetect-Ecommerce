from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from io import BytesIO
import requests
import json
import base64
import cv2
import numpy as np

app = FastAPI(title="Supermarket Billing API")

# ── Roboflow Config ──────────────────────────────────────────
API_KEY    = "******"
PROJECT_ID = "******"
VERSION    = "**"               # change to your version number
MODEL_URL  = f"https://detect.roboflow.com/{PROJECT_ID}/{VERSION}?api_key={API_KEY}"

# ── ESP32-CAM Config ─────────────────────────────────────────
ESP32_IP   = "192.168.1.100"   # ← change to your ESP32 IP from Serial Monitor
STREAM_URL = f"http://{ESP32_IP}/"

# ── Load Price Database ───────────────────────────────────────
with open("prices.json", "r") as f:
    PRICE_DB = json.load(f)

print("✅ Price database loaded:", list(PRICE_DB.keys()))


# ── Helper: Capture one frame from ESP32 ─────────────────────
def capture_frame():
    try:
        cap = cv2.VideoCapture(STREAM_URL)

        if not cap.isOpened():
            raise Exception("Cannot open ESP32 stream")

        # Read several frames to let camera warm up and stabilize
        for _ in range(10):
            cap.read()

        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            raise Exception("Failed to read frame")

        return frame

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ESP32 Error: {str(e)}")


# ── Helper: Send frame to Roboflow and get predictions ────────
def run_inference(frame):
    try:
        # Convert frame to JPEG bytes
        _, img_encoded = cv2.imencode(".jpg", frame)
        img_bytes = img_encoded.tobytes()

        # Send to Roboflow REST API
        response = requests.post(
            MODEL_URL,
            files={"file": ("image.jpg", img_bytes, "image/jpeg")},
            timeout=15
        )

        if response.status_code != 200:
            raise Exception(f"Roboflow API error: {response.text}")

        return response.json()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Error: {str(e)}")


# ── Helper: Build bill from predictions ───────────────────────
def build_bill(predictions_json):
    predictions = predictions_json.get("predictions", [])

    # Count each detected class
    detected = {}
    for pred in predictions:
        class_name  = pred["class"]
        confidence  = round(pred["confidence"], 2)

        if class_name in detected:
            detected[class_name]["quantity"] += 1
        else:
            detected[class_name] = {
                "quantity": 1,
                "confidence": confidence
            }

    # Match to price database
    bill_items   = []
    total        = 0.0
    unrecognized = []

    for class_name, info in detected.items():
        if class_name in PRICE_DB:
            unit_price = PRICE_DB[class_name]
            subtotal   = round(unit_price * info["quantity"], 2)
            total     += subtotal

            bill_items.append({
                "product"    : class_name,
                "quantity"   : info["quantity"],
                "unit_price" : unit_price,
                "subtotal"   : subtotal,
                "confidence" : info["confidence"]
            })
        else:
            unrecognized.append(class_name)

    return {
        "items"              : bill_items,
        "total"              : round(total, 2),
        "unrecognized_labels": unrecognized,
        "total_items_detected": len(predictions)
    }


# ── Helper: Draw bounding boxes on frame ─────────────────────
def draw_boxes(frame, predictions_json):
    predictions = predictions_json.get("predictions", [])

    for pred in predictions:
        x      = int(pred["x"] - pred["width"]  / 2)
        y      = int(pred["y"] - pred["height"] / 2)
        x2     = int(pred["x"] + pred["width"]  / 2)
        y2     = int(pred["y"] + pred["height"] / 2)
        label  = f"{pred['class']} {pred['confidence']:.0%}"

        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return frame


# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────

@app.get("/")
def home():
    return {
        "message" : "Supermarket Billing API is running",
        "endpoints": ["/scan", "/scan/annotated", "/prices", "/test/roboflow", "/test/esp32"]
    }


@app.get("/scan")
def scan():
    """Capture from ESP32 → run inference → return bill"""
    frame       = capture_frame()
    result      = run_inference(frame)
    bill        = build_bill(result)

    return JSONResponse(content={
        "status": "success",
        "bill"  : bill
    })


@app.get("/scan/annotated")
def scan_annotated():
    """Same as /scan but also returns annotated image as base64"""
    frame  = capture_frame()
    result = run_inference(frame)
    bill   = build_bill(result)

    # Draw boxes on frame
    annotated_frame = draw_boxes(frame.copy(), result)

    # Convert to base64 to send in JSON response
    _, buffer   = cv2.imencode(".jpg", annotated_frame)
    img_base64  = base64.b64encode(buffer).decode("utf-8")

    return JSONResponse(content={
        "status"          : "success",
        "bill"            : bill,
        "annotated_image" : img_base64  # paste into https://base64.guru to view
    })


@app.get("/prices")
def get_prices():
    """View your current price database"""
    return PRICE_DB


@app.post("/prices/add")
def add_price(product_name: str, price: float):
    """Add or update a product price"""
    PRICE_DB[product_name] = price
    with open("prices.json", "w") as f:
        json.dump(PRICE_DB, f, indent=2)
    return {"message": f"✅ Added '{product_name}' at ${price}"}


@app.delete("/prices/remove")
def remove_price(product_name: str):
    """Remove a product from price database"""
    if product_name not in PRICE_DB:
        raise HTTPException(status_code=404, detail="Product not found")
    del PRICE_DB[product_name]
    with open("prices.json", "w") as f:
        json.dump(PRICE_DB, f, indent=2)
    return {"message": f"✅ Removed '{product_name}'"}


# ── Test Endpoints (use these to debug separately) ────────────
@app.get("/test/roboflow")
def test_roboflow():
    """Test Roboflow connection using a sample image"""
    try:
        sample = requests.get("https://media.roboflow.com/dog.jpeg", timeout=10)
        response = requests.post(
            MODEL_URL,
            files={"file": ("test.jpg", sample.content, "image/jpeg")},
            timeout=15
        )
        return {
            "status"     : "success" if response.status_code == 200 else "failed",
            "status_code": response.status_code,
            "response"   : response.json()
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.get("/test/esp32")
def test_esp32():
    """Test ESP32-CAM connection only"""
    try:
        cap = cv2.VideoCapture(STREAM_URL)
        opened = cap.isOpened()
        ret, frame = cap.read()
        cap.release()
        return {
            "stream_url"  : STREAM_URL,
            "connected"   : opened,
            "frame_captured": ret,
            "frame_shape" : list(frame.shape) if ret and frame is not None else None
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}