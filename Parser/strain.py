from ultralytics import YOLO
model = YOLO("yolo26n-seg.pt")
model.train(data="datasets/obj2_loto/held_ST1/data.yaml", epochs=3, imgsz=640, batch=2)