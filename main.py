import cv2
import numpy as np
import random
import os
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix

PASTA_BASE = "Dataset_PDI"
# Define quantas imagens por classe a IA vai usar para treinar
QUANTIDADE_CLASSE = 200
CLASSES = ["Covid", "Normal", "Outros", "Viral Pneumonia"]
mapa_classes = {nome: i for i, nome in enumerate(CLASSES)}

qtd_sorteio = 200
limite_maximo = 600


# sorteia 200 numeros aleatorios de 1 até 600
# Os numeros sorteados são os numeros das fotos que vamos pegar
# abre a pasta de cada classe e pega a foto que tenha o nome: classe+"-"numero_sorteado
# faz isso para cada classe
def selecao_fotos(classes):
    dados = []  # lista local para não acumular fotos antigas se chamar a função de novo

    for classe in classes:
        pasta = os.path.join(PASTA_BASE, classe)
        numeros_sort = random.sample(range(1, limite_maximo + 1), qtd_sorteio)
        arquivos_na_pasta = os.listdir(pasta)
        prefixo = f"{classe.lower()}-"  # concatena o nome da classe com o -

        for num in numeros_sort:
            caminho = os.path.join(PASTA_BASE, classe, f"{classe}-{num}.png")
            if os.path.exists(caminho):
                dados.append({
                    "caminho": caminho,
                    "classe": classe
                })

    df = pd.DataFrame(dados)
    print("Total de fotos encontradas: ", len(df))
    # Para a IA aprender com as fotos, precisamos separar elas em grupos
    # 70% de cada caso (para ela treinar)
    # 15% das fotos - para verificar se o que ela está aprendendo bate com as fotos de validação
    # 15% das fotos - fotos que a IA nunca viu antes, é usada para dar nota real de como ela se saiu

    treino, resto = train_test_split(df, test_size=0.30, stratify=df["classe"], random_state=42)
    validacao, teste = train_test_split(resto, test_size=0.50, stratify=resto["classe"], random_state=42)
    return {
        "treino": treino,
        "validacao": validacao,
        "teste": teste,
    }


###################################
#   PROCESSAMENTO
####################################
def processar_conjunto(conjunto):
    x = []
    y = []

    for _, linha in conjunto.iterrows():
        caminho = linha["caminho"]
        classe = linha["classe"]

        tensor_img, _, _ = pre_processamento(caminho)

        x.append(tensor_img)
        y.append(mapa_classes[classe])

    # x_array: imagem já normalizadas, guarda o tensor
    # y_array: lista com o numero das classes de cada um
    x_array = np.array(x, dtype=np.float32)  # tipo de dado: numpy decimais de 32 bits
    y_array = np.array(y, dtype=np.int64)
    return x_array, y_array


def pre_processamento(caminho_img):
    # Carregar as imagens em escala de cinza
    img_cinza = cv2.imread(caminho_img, cv2.IMREAD_GRAYSCALE)
    if img_cinza is None:
        raise ValueError(f"Não foi possível carregar essa imagem: {caminho_img}")

    # Redimensiona p/ o tamanho padrão(224x224)
    img_redimensionada = cv2.resize(img_cinza, (224, 224), interpolation=cv2.INTER_AREA)

    # Aplica CLAHE (Equalização Adaptativa de Histograma Limitada por Contraste)-> realça o contraste
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_redimensionada)

    # Converte do cinza para RGB
    img_3canais = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2RGB)

    # Normaliza os valores dos pixels de [0, 255] para [0.0, 1.0]
    img_normalizada = img_3canais.astype(np.float32) / 255.0

    return img_normalizada, img_redimensionada, img_clahe


########################################
#   MODELO - TREINAMENTO E CRIAÇÃO
#######################################
epocas = 15
num_classes = 4
lote = 16


def modelo_treinar(x_treino, y_treino, x_validacao, y_validacao, epocas, num_classes, lote):
    # Rede CNN de base, mobile net, recebe imagens de dimensaão 224 altura/largura e 3 canais de cor
    # include_top = False: consigo prever minhas proprias camadas
    base = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    # Congela o que o mobileNet já consegue identificar (bordas,sombras e texturas )
    # Bom deixar "congelada" para não perder o treinamento que o mobile net já tem sobre sombras e etc
    base.trainable = False

    # começa pela base já treinada
    # -GlobalAveragePooling2D:  transforma o volume da imagem em um vetor simples
    # Dropout(0.3), desliga 30% do que ele conhece do treino para evitar decorar os dados ao invés de aprender
    # Devolve a probabilidade de cada uma das classes
    modelo = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])

    # Compila o modelo, utiliza o otimizador adam que ajusta os pesos durante o treinamento
    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # representa o erro do modelo em cada tentativa
        metrics=["accuracy"]  # porcentagem de acerto
    )

    # Verifica o valor do erro, espera 4 epocas, se não melhorar, restaura os melhores pesos
    criterio_parada = EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)

    # treinamento do modelo
    modelo.fit(
        x_treino, y_treino,
        validation_data=(x_validacao, y_validacao),
        epochs=epocas,
        batch_size=lote,
        callbacks=[criterio_parada],
        verbose=1
    )

    return modelo


def avaliar_modelo(modelo, x_teste, y_teste, classes, lote):
    print("\n" + "=" * 45)
    print("AVALIAÇÃO NO CONJUNTO DE TESTE")
    print("=" * 45)

    # Avalia no conjunto de teste (imagens que o modelo não usou no treino nem na validação)
    perda_teste, acuracia_teste = modelo.evaluate(x_teste, y_teste, batch_size=lote, verbose=0)
    print(f"Erro (loss) no teste : {perda_teste:.4f}")
    print(f"Acurácia no teste    : {acuracia_teste * 100:.2f}%")

    # Gera as probabilidades das 4 classes e escolhe a de maior valor
    probabilidades = modelo.predict(x_teste, batch_size=lote, verbose=0)
    y_pred = np.argmax(probabilidades, axis=1)

    labels_indices = list(range(len(classes)))
    print("\nRelatório por classe:")
    print(classification_report(y_teste, y_pred, labels=labels_indices, target_names=classes, zero_division=0))

    print("Matriz de confusão (linhas = real | colunas = previsto):")
    print(confusion_matrix(y_teste, y_pred, labels=labels_indices))


if __name__ == "__main__":
    df_dividido = selecao_fotos(CLASSES)

    caminho_teste = "Dataset_PDI/Covid/COVID-1.png"
    try:
        # Transforma os conjuntos divididos em arrays prontos para o modelo
        x_treino, y_treino = processar_conjunto(df_dividido["treino"])
        x_validacao, y_validacao = processar_conjunto(df_dividido["validacao"])
        x_teste, y_teste = processar_conjunto(df_dividido["teste"])

        print("Shapes|| Treino:", x_treino.shape, "| Val:", x_validacao.shape, "| Teste:", x_teste.shape)

        # Treina o modelo
        modelo = modelo_treinar(
            x_treino, y_treino,
            x_validacao, y_validacao,
            epocas, num_classes, lote
        )

        # Avalia o modelo no conjunto de teste e exibe no terminal
        avaliar_modelo(modelo, x_teste, y_teste, CLASSES, lote)

        """"    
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
        """

    except Exception as e:
        print(f"Erro na validação: {e}")
