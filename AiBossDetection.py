
import tkinter as tk
import torch
from tkinter import filedialog, messagebox, Toplevel, ttk
from PIL import Image, ImageTk, UnidentifiedImageError, ImageGrab
import numpy as np
import pathlib
from pathlib import Path
pathlib.PosixPath = pathlib.WindowsPath

from yamlreader import *

img_tk = None
selected_image_path = None
yml_data = None
PredictionBTN = None
image_label = None
result_img = None
windowSize = (600,400)
imagePadding = (30,100)
device = None
model = None

def on_button_click(id):
    new_window = Toplevel(root)
    new_window.title("Data of Boss Monster")
    new_window.geometry("1000x800")

    label_name = tk.Label(new_window, text=f"Name : {yml_data['classes'][id]['name']}", font=("Arial", 14))
    label_name.pack(pady=(20, 10))

    label_health = tk.Label(new_window, text=f"HP : {yml_data['classes'][id]['health']}", font=("Arial", 14))
    label_health.pack(pady=(20, 10))

    label_attackDmage = tk.Label(new_window, text=f"AttackDamage : {yml_data['classes'][id]['attackDamage']}", font=("Arial", 14))
    label_attackDmage.pack(pady=(20, 10))

    label_attackRate = tk.Label(new_window, text=f"AttackRate: {yml_data['classes'][id]['attackRate']}", font=("Arial", 14))
    label_attackRate.pack(pady=(20, 10))

    label_dropItem = tk.Label(new_window, text=f"DropItem : {yml_data['classes'][id]['dropItem']}", font=("Arial", 14))
    label_dropItem.pack(pady=(20, 10))

    label_strategy = tk.Label(new_window, text=f"strategy : {yml_data['classes'][id]['strategy']}", font=("Arial", 14))
    label_strategy.pack(pady=(20, 10))

    close_button = tk.Button(new_window, text="Close", command=new_window.destroy)
    close_button.pack(pady=(20, 10))

def Prediction_BTN():
    global image_label, result_img, yml_data, device, model
    PredictionBTN.pack_forget()

    
    img_path = selected_image_path

    img = Image.open(img_path).convert('RGB')
    
    # Convert the image to a tensor and normalize
    img_tensor = torch.from_numpy(np.array(img)).to(device).float().div(255.0).permute(2, 0, 1).unsqueeze(0)

    results = model(img)

    result_img = results.render()[0]
    result_img = Image.fromarray(result_img)
    result_img = result_img.resize((windowSize[0] - imagePadding[0], windowSize[1] - imagePadding[1]))
    result_img_tk = ImageTk.PhotoImage(result_img)
    image_label.forget()
    image_label_new = tk.Label(root)
    image_label_new.pack()
    image_label_new.config(image=result_img_tk)
    image_label_new.image = result_img_tk

    classList = list(dict.fromkeys(results.pandas().xyxy[0]['class']))

    buttons = []

    for c in classList:
        button_text = f"{yml_data['classes'][c]['name']}"
        button = tk.Button(root, text=button_text, command=lambda n=c: on_button_click(n))
        button.pack(pady=5)
        buttons.append(button)
    


def select_image_BTN():
    global img_tk, selected_image_path, PredictionBTN
    filePath = filedialog.askopenfilename()
    if filePath:
        try:
            root.geometry(str(windowSize[0]) + "x" + str(windowSize[1]))
            img = Image.open(filePath)

            SelectImageBtn.pack_forget()
            CaptureImageBtn.pack_forget()

            img = img.resize((windowSize[0] - imagePadding[0], windowSize[1] - imagePadding[1]))

            img_tk = ImageTk.PhotoImage(img)
            print("Successfully Loaded Image File. File Path : ", filePath)

            image_label.config(image=img_tk)

            selected_image_path = filePath

            frame = tk.Frame(root)
            frame.pack(side=tk.BOTTOM, pady=20, padx=20)

            PredictionBTN = tk.Button(frame, text="Prediction Start!", command=Prediction_BTN)
            PredictionBTN.pack()


        except UnidentifiedImageError:
            messagebox.showerror("오류", "이미지 파일이 아닙니다. 올바른 파일을 선택해주세요.")
        except Exception as e:
            messagebox.showerror("오류", f"파일을 열 수 없습니다: {e}")

def capture_screen_BTN():
    global img_tk, selected_image_path, PredictionBTN
    img = ImageGrab.grab()
    img = img.resize((windowSize[0] - imagePadding[0], windowSize[1] - imagePadding[1]))

    img_tk = ImageTk.PhotoImage(img)
    print("Successfully Captured Screen")

    SelectImageBtn.pack_forget()
    CaptureImageBtn.pack_forget()
    
    image_label.config(image=img_tk)
    
    selected_image_path = 'screen_capture.png'
    img.save(selected_image_path)

    frame = tk.Frame(root)
    frame.pack(side=tk.BOTTOM, pady=20, padx=20)

    PredictionBTN = tk.Button(frame, text="Prediction Start!", command=Prediction_BTN)
    PredictionBTN.pack()



device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using {} device'.format(device))
yolov5_path = Path('yolov5')
model = torch.hub.load('./yolov5', 'custom', path=str(yolov5_path / 'runs/train/exp/weights/best.pt'), force_reload=True, verbose=True, source='local')
model.eval()
model.to(device)

yml_data = readYml()

root = tk.Tk()
root.title("Image viewer")
root.geometry(str(windowSize[0]//3) + "x" + str(windowSize[1]//2))

image_label = tk.Label(root)
image_label.pack()

SelectImageBtn = tk.Button(root, text="Select Image", command=select_image_BTN)
SelectImageBtn.pack(pady=20, padx=20)

CaptureImageBtn = tk.Button(root, text="Capture Image", command=capture_screen_BTN)
CaptureImageBtn.pack(pady=20, padx=20)

root.mainloop()
