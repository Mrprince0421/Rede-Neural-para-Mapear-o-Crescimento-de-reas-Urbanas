import json
import os
import sys

# Tenta importar a biblioteca de imagens (Pillow)
try:
    from PIL import Image
except ImportError:
    print("ERRO: A biblioteca 'Pillow' é necessária para este script.")
    print("Por favor, instale-a executando: pip install Pillow")
    sys.exit(1)

# --- CONFIGURAÇÕES ---

# 1. Nome do seu arquivo JSON
JSON_FILE = 'labels_my-project-name_2025-11-16-05-27-37.json'

# 2. Nome da pasta onde estão suas IMAGENS (img10.png, img11.png, etc.)
#    O script PRECISA desta pasta para ler as dimensões das imagens.
IMAGE_DIR = 'convert'

# 3. Nome da pasta onde os arquivos .txt do YOLO serão salvos
LABEL_OUTPUT_DIR = 'labels_yolo'

# 4. Mapeamento das suas classes para números (IDs)
#    IMPORTANTE: O YOLO usa números (0, 1, 2...).
#    "cidade" será a classe 0
#    "rio" será a classe 1
CLASS_MAP = {
    "cidade": 0,
    "rio": 1
}


# --- FIM DAS CONFIGURAÇÕES ---


def create_yaml_file():
    """
    Cria o arquivo data.yaml necessário para o treinamento do YOLOv8.
    Você DEVE editar os caminhos 'path', 'train' e 'val' neste arquivo.
    """

    # Gera o conteúdo dos nomes das classes dinamicamente
    names_content = ""
    for label, class_id in CLASS_MAP.items():
        names_content += f"  {class_id}: {label}\n"

    yaml_content = f"""
# Este arquivo foi gerado automaticamente pelo script de conversão.
#
# ATENÇÃO: Você DEVE editar os campos 'path', 'train' e 'val' abaixo
# para que apontem para os locais corretos no seu computador.
#
# 'path' deve ser o caminho absoluto para a pasta principal do seu dataset.
# 'train' e 'val' devem ser os caminhos relativos (dentro do 'path') 
# para as pastas que contêm suas imagens de treino e validação.
#
# Exemplo de estrutura de pastas recomendada:
# /home/marcos/meu_tcc/datasets/sar_urbano/
#   data.yaml  <-- (Este arquivo)
#   images/
#     train/
#       img10.png
#       ...
#     val/
#       img70.png
#       ...
#   labels/  <-- (A pasta '{LABEL_OUTPUT_DIR}' que este script criou)
#     train/
#       img10.txt
#       ...
#     val/
#       img70.txt
#       ...
#
# Com a estrutura acima, seu 'path' seria: /home/marcos/meu_tcc/datasets/sar_urbano
# E os campos 'train' e 'val' estariam corretos como 'images/train' e 'images/val'
# (Assumindo que você dividiu suas imagens e labels nessas pastas)

path: /caminho/absoluto/para/seu/dataset  # MUDE ISSO
train: images/train                       # MUDE ISSO (ou aponte para 'images' se não for dividir)
val: images/val                           # MUDE ISSO (ou aponte para 'images' se não for dividir)

# Nomes das classes (gerados automaticamente)
names:
{names_content}
"""

    # Salva o data.yaml dentro da pasta de labels_yolo
    # Você provavelmente vai querer movê-lo para a raiz do seu dataset.
    yaml_path = os.path.join(LABEL_OUTPUT_DIR, 'data.yaml')
    try:
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        print(f"\nArquivo '{yaml_path}' criado com sucesso.")
        print("IMPORTANTE: Lembre-se de editar os campos 'path', 'train' e 'val' nesse arquivo!")
    except Exception as e:
        print(f"ERRO ao criar o arquivo 'data.yaml': {e}")


def convert_via_to_yolo():
    """
    Converte anotações do tipo VIA (VGG Image Annotator) para o formato
    de segmentação do YOLOv8.
    """
    # 1. Verificar se a pasta de imagens existe
    if not os.path.exists(IMAGE_DIR):
        print(f"ERRO: A pasta de imagens '{IMAGE_DIR}' não foi encontrada.")
        print("Por favor, crie esta pasta e coloque seus arquivos .png/.jpg dentro dela.")
        print("O script precisa ler as imagens para obter suas dimensões.")
        sys.exit(1)

    # 2. Criar o diretório de saída se não existir
    if not os.path.exists(LABEL_OUTPUT_DIR):
        os.makedirs(LABEL_OUTPUT_DIR)
        print(f"Diretório '{LABEL_OUTPUT_DIR}' criado.")

    # 3. Carregar o arquivo JSON
    try:
        with open(JSON_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"ERRO: Arquivo JSON '{JSON_FILE}' não encontrado.")
        print("Verifique se o nome do arquivo JSON está correto e no mesmo diretório do script.")
        return
    except json.JSONDecodeError:
        print(f"ERRO: O arquivo '{JSON_FILE}' não é um JSON válido.")
        return

    print(f"Iniciando conversão... Processando {len(data)} imagens do JSON.")

    images_processed = 0
    images_skipped = 0
    total_polygons = 0

    # 4. Iterar sobre cada imagem no JSON (formato VIA usa filename como chave)
    for filename, image_data in data.items():

        # 5. Obter as dimensões da imagem (CRUCIAL para normalização)
        image_path = os.path.join(IMAGE_DIR, filename)
        try:
            # Abre a imagem para pegar largura e altura
            with Image.open(image_path) as img:
                img_width, img_height = img.size
        except FileNotFoundError:
            print(f"  AVISO: Imagem '{filename}' não encontrada em '{IMAGE_DIR}'. Pulando esta imagem.")
            images_skipped += 1
            continue
        except Exception as e:
            print(f"  ERRO ao abrir a imagem '{filename}': {e}. Pulando.")
            images_skipped += 1
            continue

        yolo_lines = []  # Armazena as linhas para este arquivo .txt

        # 6. Iterar sobre as 'regions' (anotações de polígono)
        regions = image_data.get("regions", {})
        if not regions:
            print(f"  INFO: Imagem '{filename}' não possui anotações (regions). Criando arquivo .txt vazio.")

        for region_id, region in regions.items():
            shape_attrs = region.get("shape_attributes")
            region_attrs = region.get("region_attributes")

            if not shape_attrs or not region_attrs:
                print(f"  AVISO: Região {region_id} na imagem {filename} está mal formatada. Pulando.")
                continue

            # 7. Obter a classe (label) e mapear para o ID numérico
            label = region_attrs.get("label")
            if not label:
                print(f"  AVISO: Região {region_id} na imagem {filename} não tem 'label'. Pulando.")
                continue

            class_id = CLASS_MAP.get(label)
            if class_id is None:
                print(f"  AVISO: Label '{label}' na imagem {filename} não foi encontrada no CLASS_MAP. Pulando.")
                continue

            # 8. Obter os pontos do polígono
            if shape_attrs.get("name") != "polygon":
                print(
                    f"  AVISO: Região {region_id} na imagem {filename} não é um polígono ('{shape_attrs.get('name')}'). Pulando.")
                continue

            x_points = shape_attrs.get("all_points_x", [])
            y_points = shape_attrs.get("all_points_y", [])

            if not x_points or not y_points or len(x_points) != len(y_points):
                print(
                    f"  AVISO: Coordenadas 'all_points' inválidas para a região {region_id} na imagem {filename}. Pulando.")
                continue

            # 9. Normalizar e formatar os pontos para o formato YOLO
            # Formato YOLO: [class_id] [x1_norm] [y1_norm] [x2_norm] [y2_norm] ...
            normalized_points = []
            for x, y in zip(x_points, y_points):
                # Normaliza dividindo pela dimensão da imagem
                x_norm = x / img_width
                y_norm = y / img_height

                # Garante que os valores fiquem entre 0.0 e 1.0
                x_norm = max(0.0, min(1.0, x_norm))
                y_norm = max(0.0, min(1.0, y_norm))

                normalized_points.append(str(round(x_norm, 6)))  # Arredonda para 6 casas decimais
                normalized_points.append(str(round(y_norm, 6)))

            # 10. Criar a linha final
            if normalized_points:
                yolo_line = f"{class_id} " + " ".join(normalized_points)
                yolo_lines.append(yolo_line)
                total_polygons += 1

        # 11. Escrever o arquivo .txt para a imagem
        # (Ex: 'img10.png' -> 'img10.txt')
        txt_filename = os.path.splitext(filename)[0] + ".txt"
        txt_output_path = os.path.join(LABEL_OUTPUT_DIR, txt_filename)

        try:
            with open(txt_output_path, 'w', encoding='utf-8') as f_txt:
                f_txt.write("\n".join(yolo_lines))
            images_processed += 1
        except Exception as e:
            print(f"  ERRO ao escrever o arquivo '{txt_output_path}': {e}")
            images_skipped += 1

    print("\n--- Conversão Concluída ---")
    print(f"Total de imagens processadas: {images_processed}")
    print(f"Total de polígonos convertidos: {total_polygons}")
    print(f"Total de imagens puladas (não encontradas): {images_skipped}")

    # 12. Criar o arquivo data.yaml de exemplo
    if images_processed > 0:
        create_yaml_file()
    else:
        print("Nenhuma imagem foi processada, arquivo data.yaml não será criado.")


# --- Ponto de Entrada Principal do Script ---
if __name__ == "__main__":
    convert_via_to_yolo()