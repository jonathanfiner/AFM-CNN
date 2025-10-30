from torchvision.models import mobilenet_v2 
import torch
from PIL import Image 
from torchvision import transforms
import os
import shutil

IMAGE_SIZE = 102

image_folder = r'Images/EDS/labelled'
output_folder = r'Images/EDS/inferred_wrong'

model = mobilenet_v2(weights=None)
model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 5)
model.load_state_dict(torch.load(r'D:\applications\ColD-Model-main\ColD_model.pt'))
model.eval()

transform = transforms.Compose([transforms.Lambda(lambda img: img.convert("RGB")),
                                     transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                                     transforms.ToTensor()])

images = []
for f in os.listdir(image_folder):
    #correct_label = 0 if f[0] == '4' else 1
    correct_label = int(f[0])
    image = Image.open(image_folder + r'/' + f)
    image = transform(image).unsqueeze(0)
    prediction = model(image)
    pred_label = prediction.argmax(dim=1).item()
    if pred_label != correct_label:
        shutil.copy(image_folder + r'/' + f, output_folder + r'/' + f)
        