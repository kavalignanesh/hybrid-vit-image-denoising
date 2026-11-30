
import os
import time
import cv2

from flask import Flask, render_template, request, redirect, url_for, session
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from filters.gaussian import apply_gaussian
from filters.median import apply_median
from filters.Bilateral import apply_bilateral
from vit_model.inference import vit_denoise
from vit_model.inference_v2 import vit_v2_denoise

app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY", "denoising-project-local-secret"
)

@app.context_processor
def inject_cache_bust():
    return {"cache_bust": int(time.time() * 1000)}

@app.after_request
def disable_browser_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_PATH = os.path.join(BASE_DIR, "static", "input.jpg")
OUTPUT_PATH = os.path.join(BASE_DIR, "static", "output.jpg")
HISTORY_DIR = os.path.join(BASE_DIR, "static", "history")
VIT_OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "vit_results")

os.makedirs(os.path.dirname(UPLOAD_PATH), exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)
os.makedirs(VIT_OUTPUT_DIR, exist_ok=True)

history = []

def clear_saved_results():
    global history
    history.clear()

    for path in (UPLOAD_PATH, OUTPUT_PATH):
        if os.path.isfile(path):
            os.remove(path)

    # Clear history result images.
    os.makedirs(HISTORY_DIR, exist_ok=True)
    for filename in os.listdir(HISTORY_DIR):
        file_path = os.path.join(HISTORY_DIR, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

    # Delete only generated ViT result JPGs. Preserve PNG project data.
    os.makedirs(VIT_OUTPUT_DIR, exist_ok=True)
    for filename in os.listdir(VIT_OUTPUT_DIR):
        if filename.startswith(("vit_", "vit_v2_")) and filename.endswith(".jpg"):
            os.remove(os.path.join(VIT_OUTPUT_DIR, filename))

def compute_metrics(img1, img2):
    psnr = peak_signal_noise_ratio(img1, img2, data_range=255)
    ssim = structural_similarity(
        img1, img2, channel_axis=-1, data_range=255
    )
    return psnr, ssim

@app.route("/", methods=["GET", "POST"])
def index():
    global history

    if request.method == "POST":
        image_file = request.files.get("image")
        method = request.form.get("method")

        if not image_file or not image_file.filename or not method:
            return render_template("index.html", show=False, history=history)

        image_file.save(UPLOAD_PATH)
        img_color = cv2.imread(UPLOAD_PATH)

        if img_color is None:
            return render_template("index.html", show=False, history=history)

        if method == "gaussian":
            output = apply_gaussian(img_color)
            method_name = "Gaussian Filter"
        elif method == "median":
            output = apply_median(img_color)
            method_name = "Median Filter"
        elif method == "bilateral":
            output = apply_bilateral(img_color)
            method_name = "Bilateral Filter"
        elif method == "vit":
            output = vit_denoise(img_color)
            method_name = "Original Vision Transformer"
        elif method == "vit_v2":
            output = vit_v2_denoise(img_color)
            method_name = "Hybrid Vision Transformer V2"
        else:
            return render_template("index.html", show=False, history=history)

        cv2.imwrite(OUTPUT_PATH, output)

        timestamp = int(time.time() * 1000)
        history_img_path = os.path.join(
            HISTORY_DIR, f"output_{timestamp}.jpg"
        )
        cv2.imwrite(history_img_path, output)

        if method in ("vit", "vit_v2"):
            vit_out_path = os.path.join(
                VIT_OUTPUT_DIR, f"{method}_{timestamp}.jpg"
            )
            cv2.imwrite(vit_out_path, output)

        psnr, ssim = compute_metrics(img_color, output)

        history.insert(0, {
            "method": method_name,
            "psnr": f"{psnr:.2f}",
            "ssim": f"{ssim:.4f}"
        })
        history = history[:5]

        session["result"] = {
            "psnr": f"{psnr:.2f}",
            "ssim": f"{ssim:.4f}"
        }

        # Redirect prevents browser refresh from repeating the upload.
        return redirect(url_for("index"))

    # Show results once after processing.
    result = session.pop("result", None)

    if result:
        return render_template(
            "index.html",
            show=True,
            output_psnr=result["psnr"],
            output_ssim=result["ssim"],
            history=history
        )

    # A normal page visit or refresh starts with a clean workspace.
    clear_saved_results()
    return render_template("index.html", show=False, history=[])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
