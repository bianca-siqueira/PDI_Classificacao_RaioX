!pip install opencv-python

import cv2
import numpy as np
import matplotlib.pyplot as plt

def pre_processamento(caminho_img):

    #Carregar as imagens em escala de cinza
    img_cinza = cv2.imread(caminho_img, cv2.IMREAD_GRAYSCALE)
    if img_cinza is None:
        raise ValueError(f"Não foi possível carregar essa imagem: {caminho_img}")

    #Redimensiona p/ o tamanho padrão(224x224)
    img_redimensionada = cv2.resize(img_cinza, (224, 224), interpolation=cv2.INTER_AREA)

    #Aplica CLAHE (Equalização Adaptativa de Histograma Limitada por Contraste)-> realça o contraste
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_redimensionada)

    #Converte do cinza para RGB
    img_3canais = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2RGB)

    #Normaliza os valores dos pixels de [0, 255] para [0.0, 1.0] 
    img_normalizada = img_3canais.astype(np.float32) / 255.0

    return img_normalizada, img_redimensionada, img_clahe

if __name__ == "__main__":
    caminho_teste = "Dataset_PDI/Covid/COVID-1.png"

    try:
            tensor_final, original_redim, com_clahe = pre_processamento(caminho_teste)
    
            #Informações para checar se está certo
            print(" -- Pré processamento da imagem --")
            print(f"Shape: {tensor_final.shape}")              #(224, 224, 3)
            print(f"Tipo de dado: {tensor_final.dtype}")       #float32
            print(f"Valor mínimo: {tensor_final.min():.4f}")   # >= 0.0
            print(f"Valor máximo: {tensor_final.max():.4f}")   # <= 1.0
    
            #Plot de comparação -> antes VS depois
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            
            axes[0].imshow(original_redim, cmap="gray")
            axes[0].set_title("Original")
            axes[0].axis("off")
    
            axes[1].imshow(com_clahe, cmap="gray")
            axes[1].set_title("Após Filtro CLAHE")
            axes[1].axis("off")
    
            plt.tight_layout()
            plt.show()
    
    except Exception as e:
        print(f"Erro na validação: {e}")
