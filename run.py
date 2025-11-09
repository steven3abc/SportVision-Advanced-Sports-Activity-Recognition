from net import my_network
import torch
import cv2
import numpy as np
from torch.autograd import Variable
import tkinter as tk
from tkinter import filedialog

# Dictionary mapping class indices to sport names
SPORT_CLASSES = {
    0: "Horseshoes",
    1: "Ice Climbing",
    2: "Polo",
    3: "Rock Climbing",
    4: "Air Hockey",
    5: "Baton Twirling",
    6: "Sumo Wrestling",
    7: "Cricket",
    8: "Golf",
    9: "Tennis",
    10: "Rowing",
    11: "Track Cycling"
}

def predict_image(image_path):
    # Set device and number of classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 12

    # Load model and weights
    model = my_network(num_classes).to(device)
    model.load_state_dict(torch.load("w_312552053.pth"))
    model.eval()

    # Read and preprocess image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    # Convert image format
    image = torch.from_numpy(np.float32(image.transpose(2, 0, 1)))
    image = image.unsqueeze(0)  # Add batch dimension
    image = Variable(image).to(device)

    # Make prediction
    with torch.no_grad():
        output = model(image)
        predicted_class = torch.argmax(output).item()

    return predicted_class

def select_image():
    # Create and hide the root window
    root = tk.Tk()
    root.withdraw()

    # Open file dialog and get the file path
    file_path = filedialog.askopenfilename(
        title="Select Image File",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"),
            ("All files", "*.*")
        ]
    )
    return file_path

if __name__ == "__main__":
    # Open file dialog to select image
    image_path = select_image()
    
    if image_path:  # If a file was selected
        try:
            class_idx = predict_image(image_path)
            sport_name = SPORT_CLASSES[class_idx]
            print(f"Prediction result: {sport_name}")
        except Exception as e:
            print(f"Error occurred: {str(e)}")
    else:
        print("No file selected.")