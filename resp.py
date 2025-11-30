from ultralytics import YOLO


model = YOLO("runs/segment/sar_model5/weights/best.pt")


results = model(
    "img5.png",
    conf=0.9
)

# Salvar a predição com máscara desenhada
results[0].save(filename="saida.png")
print("✅ Resultado salvo como saida.png")
