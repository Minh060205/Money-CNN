from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import pickle

# --- Load model ---
MODEL_PATH = "money_cnn.h5"
model = load_model(MODEL_PATH)

# --- Load labels từ money_classes.txt ---
CLASSES_PATH = "money_classes.txt"
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    class_labels = [line.strip() for line in f.readlines()]

# ⚠️ IMG_SIZE phải giống khi train
IMG_SIZE = (64, 64)

# Fun facts cho từng loại tiền (ví dụ)
money_facts = {
    "100": "Tiền 100 có màu xanh lục chủ đạo và hình ảnh Hồ Chí Minh.",
    "200": "Tiền 200 có màu tím nhẹ và kích thước lớn hơn.",
    "500": "Tiền 500 có màu xanh dương đặc trưng.",
    "1000": "Tiền 1000 có màu đỏ tươi và hình ảnh đặc biệt.",
    # Thêm các loại khác nếu cần
}

def predict_img(path):
    img = image.load_img(path, target_size=IMG_SIZE)
    x = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)
    probs = model.predict(x, verbose=0)[0]

    # Lấy top-1
    idx = int(np.argmax(probs))
    label = class_labels[idx]
    conf = probs[idx] * 100

    # Trả về danh sách xác suất
    prob_list = [
        {"label": class_labels[i], "conf": f"{probs[i]*100:.2f}%"}
        for i in range(len(class_labels))
    ]

    return label, conf, prob_list

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", result=None)
        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", result=None)

        # Lưu ảnh vào static/
        filename = file.filename
        filepath = os.path.join("static", filename)
        file.save(filepath)

        # Dự đoán
        label, conf, probs = predict_img(filepath)
        fact = money_facts.get(label, "No fun fact available.")
        result = {
            "label": label,
            "conf": f"{conf:.2f}%",
            "fact": fact,
            "img": filename,
            "probs": probs
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
