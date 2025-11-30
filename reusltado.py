import os
import glob
from PIL import Image

def mostrar_treino(run_dir="runs/segment/sar_model14"):
    """
    Mostra o gráfico de resultados do treinamento (results.png)
    """
    results_path = os.path.join(run_dir, "results.png")
    if os.path.exists(results_path):
        img = Image.open(results_path)
        img.show()
        print(f"✅ Mostrando gráfico de treino: {results_path}")
    else:
        print("⚠️ Nenhum results.png encontrado nessa pasta.")

def mostrar_predicoes(predict_dir="runs/segment/predict"):
    """
    Mostra todas as imagens geradas pela predição
    """
    pred_files = glob.glob(os.path.join(predict_dir, "*.jpg")) + \
                 glob.glob(os.path.join(predict_dir, "*.png"))

    if not pred_files:
        print("⚠️ Nenhuma imagem de predição encontrada.")
        return

    print(f"✅ Encontradas {len(pred_files)} imagens de predição.")
    for file in pred_files:
        img = Image.open(file)
        img.show()
        print(f"Mostrando: {file}")

if __name__ == "__main__":
    # Ajuste o número da pasta conforme o treino salvo
    mostrar_treino("runs/segment/sar_model14")

    # Ajuste também se o YOLO criou predict2, predict3...
    mostrar_predicoes("runs/segment/predict")
