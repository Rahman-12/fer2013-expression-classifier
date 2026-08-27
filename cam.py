from PIL import Image
from torchvision import transforms
import torch
import cv2
from cam_model import ferClassifier
cap = cv2.VideoCapture(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ferClassifier()
model = torch.load(r'C:\Users\yusuf\OneDrive\Documents\projects\python _projects\Face expression recognition\fcam_model.pt',
                   map_location=device, weights_only=False)
class_names = ['angry', 'disgust', 'fear',
               'happy', 'neutral', 'sad', 'surprise']
img_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5), std=(0.5))
])
frame_count = 0
label = 'Detecting...'
while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_count += 1

    if frame_count % 30 == 0:
        pil_image = Image.fromarray(frame_rgb)
        img_tensor = img_transform(pil_image)
        img_tensor = img_tensor.unsqueeze(0)
        img_tensor = img_tensor.to(device)
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        label = class_names[predicted.item()]

    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Webcam', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
