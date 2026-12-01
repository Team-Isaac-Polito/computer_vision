'''
Usage of the model with the camera, to check if model correctly detects the objects
'''
from ultralytics import YOLO
import cv2
import torch

#select correct device
if torch.cuda.is_available():
    print("Cuda")
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    print("Cuda not available, use mps")
    device = torch.device("mps")
else:
    print("Use CPU")
    device = torch.device("cpu")

# Load YOLO model
model = YOLO("hazmat_detection/runs/detect2/train/weights/best.pt")

# Initialize webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert frame to tensor
    #img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model(frame, device=device)
    
    # Process results
    for result in results:
        bbox = result.boxes.xyxy
        labels = [result.names[cls.item()] for cls in result.boxes.cls.int()]
        confs = result.boxes.conf
        for i, conf in enumerate(confs):
            if conf > 0.5:  # Confidence threshold
                x1, y1, x2, y2 = bbox[i]
                label = labels[i]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                cv2.putText(frame, f'{label}: {conf:.2f}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    
    # Display the frame
    cv2.imshow('YOLO Detection', frame)
    
    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()