from flask import Flask, render_template, request
import os
import cv2
from colorize import colorize_image

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["STATIC_FOLDER"] = STATIC_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return "No file uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No selected file"

    input_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    output_path = os.path.join(app.config["STATIC_FOLDER"], "output.png")
    gray_path = os.path.join(app.config["STATIC_FOLDER"], "grayscale.png")

    file.save(input_path)

    # Save grayscale for display
    gray_img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(gray_path, gray_img)

    # Colorize image
    colorize_image(input_path, output_path)

    return render_template(
        "index.html",
        original_image="grayscale.png",
        output_image="output.png"
    )


if __name__ == "__main__":
    app.run(debug=True)