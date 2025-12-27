import os
import cv2
import time
import torch
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO

# -----------------------------
# Device Selection
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Config
# -----------------------------
MODEL_PATH = ## MODEL PATH HERE ## "yolov8n.pt"
RESULT_DIR = "result"
os.makedirs(RESULT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)
model.to(DEVICE)

# -----------------------------
# Tkinter Window
# -----------------------------
root = tk.Tk()
root.title(f"YOLO Image / Video Inference ({DEVICE.upper()})")
root.geometry("950x700")

image_label = tk.Label(root)
image_label.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=5)

fps_label = tk.Label(root, text="", font=("Arial", 12))
fps_label.pack(pady=5)

current_image = None
cap = None
out = None
paused = False
last_time = time.time()

# -----------------------------
# Frame Göster
# -----------------------------
def show_frame(frame):
    global current_image
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    img = img.resize((650, 480))
    current_image = ImageTk.PhotoImage(img)
    image_label.config(image=current_image)



# -----------------------------
# Benzersiz Dosya Yolu Al
# -----------------------------
def get_unique_path(folder, filename):
    base, ext = os.path.splitext(filename)
    counter = 1
    path = os.path.join(folder, filename)

    while os.path.exists(path):
        path = os.path.join(folder, f"{base}_{counter}{ext}")
        counter += 1

    return path


# -----------------------------
# Görsel Yükle
# -----------------------------
def load_image():
    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )
    if not path:
        return

    results = model(path, device=DEVICE)
    r = results[0]

    if len(r.boxes) == 0:
        messagebox.showwarning("Uyarı", "Nesne tespit edilemedi.")
        return

    box = r.boxes[0]
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    class_name = model.names[cls_id]

    annotated = r.plot()
    filename = f"{class_name}.jpg"
    save_path = get_unique_path(RESULT_DIR, filename)
    cv2.imwrite(save_path, annotated)


    # Eğer önceki video varsa üstüne yaz
    if os.path.exists(save_path):
        os.remove(save_path)

    cv2.imwrite(save_path, annotated)

    show_frame(annotated)
    result_label.config(
        text=f"Görsel Tahmin: {class_name} | %{conf*100:.2f}"
    )
    fps_label.config(text=f"Device: {DEVICE.upper()}")

# -----------------------------
# Video Yükle
# -----------------------------
def load_video():
    global cap, out, paused, last_time

    path = filedialog.askopenfilename(
        filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
    )
    if not path:
        return

    cap = cv2.VideoCapture(path)
    paused = False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    frame_delay = int(1000 / fps_video)

    filename = "video_result.mp4"
    out_path = get_unique_path(RESULT_DIR, filename)




    if os.path.exists(out_path):
        os.remove(out_path)


    
    out = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_video,
        (width, height)
    )

    last_time = time.time()

    def play_video():
        global last_time

        if paused:
            root.after(50, play_video)
            return

        ret, frame = cap.read()
        if not ret:
            cap.release()
            out.release()
            result_label.config(text="Video tamamlandı ve kaydedildi.")
            return

        start = time.time()
        results = model(frame, device=DEVICE, verbose=False)
        r = results[0]
        end = time.time()

        infer_fps = 1 / (end - start)

        if len(r.boxes) > 0:
            box = r.boxes[0]
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]
            result_label.config(
                text=f"Video Tahmin: {class_name} | %{conf*100:.2f}"
            )

        annotated = r.plot()

        cv2.putText(
            annotated,
            f"FPS: {infer_fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        out.write(annotated)
        show_frame(annotated)

        fps_label.config(
            text=f"Inference FPS: {infer_fps:.2f} | Device: {DEVICE.upper()}"
        )

        root.after(frame_delay, play_video)

    play_video()


def pause_video():
    global paused
    paused = True

def resume_video():
    global paused
    paused = False

def clear_screen():
    global cap, out, current_image
    if cap:
        cap.release()
    if out:
        out.release()
    cap = None
    out = None
    current_image = None
    image_label.config(image="")
    result_label.config(text="")
    fps_label.config(text="")

# -----------------------------
# Buttons
# -----------------------------
btn_frame = tk.Frame(root)
btn_frame.pack(pady=20)

tk.Button(btn_frame, text="Görsel Yükle", width=18, command=load_image).grid(row=0, column=0, padx=5)
tk.Button(btn_frame, text="Video Yükle", width=18, command=load_video).grid(row=0, column=1, padx=5)
tk.Button(btn_frame, text="Pause", width=18, command=pause_video).grid(row=0, column=2, padx=5)
tk.Button(btn_frame, text="Resume", width=18, command=resume_video).grid(row=0, column=3, padx=5)
tk.Button(btn_frame, text="Temizle", width=18, command=clear_screen).grid(row=0, column=4, padx=5)

root.mainloop()
