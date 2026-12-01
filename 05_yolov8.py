"""Optional - YOLOv8 object detection.  pip install ultralytics"""
from ultralytics import YOLO

model = YOLO("yolov8n.pt")                     # nano = fast; try yolov8s.pt for more accuracy
model.train(data="data.yaml", epochs=50, imgsz=640, batch=16, patience=10, project="runs", name="bird_drone")
metrics = model.val(data="data.yaml", split="val")
print("mAP50:", metrics.box.map50, " mAP50-95:", metrics.box.map)
model.predict(source="object_detection_Dataset/test/images", conf=0.25, save=True,
              project="runs", name="predict")    # annotated images saved in runs/predict
