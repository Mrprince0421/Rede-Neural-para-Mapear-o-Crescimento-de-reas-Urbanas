from ultralytics import YOLO

# Carregar o modelo
model = YOLO("yolov8n-seg.pt")

# Força o uso da CPU para evitar o erro da NVIDIA
device = "cpu"
print("Usando CPU para o treinamento.")

results = model.train(
    data="arquivo.yaml",
    epochs=200,
    imgsz=640,
    batch=16,
    name="sar_model",
    device=device
)