import numpy as np
import random
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
from app import CLASSES, DISPLAY_CLASSES, PROCESSING, decode_image, preprocess_gray

ROOT = Path(__file__).resolve().parent
PASTA_BASE = ROOT / "Dataset_PDI"
# Total de imagens por classe, somando treino, validação e teste
QUANTIDADE_CLASSE = 200
mapa_classes = {nome: i for i, nome in enumerate(CLASSES)}

# Pastas reais da base; os arquivos mantêm seus nomes originais.
PASTAS = {"Covid": "Covid", "Normal": "Normal", "Outros": "Outros", "Viral Pneumonia": "Pneumonia_Viral"}


def selecao_fotos(classes):
    if list(classes) != CLASSES:
        raise ValueError("Utilize as quatro classes na ordem original do projeto.")
    if QUANTIDADE_CLASSE < 10:
        raise ValueError("Use pelo menos dez imagens únicas por classe.")
    dados = []
    vistos = {}
    rng = random.Random(42)
    for classe in classes:
        pasta = Path(PASTA_BASE) / PASTAS[classe]
        if not pasta.is_dir():
            raise ValueError(f"Pasta não encontrada: {pasta}. Extraia a base em Dataset_PDI.")
        arquivos = sorted(p for p in pasta.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        rng.shuffle(arquivos)
        selecionadas = 0
        for caminho in arquivos:
            gray, _ = decode_image(caminho.read_bytes())
            pixel_hash = hashlib.sha256(str(gray.shape).encode() + gray.tobytes()).hexdigest()
            if pixel_hash in vistos:
                if vistos[pixel_hash] != classe:
                    raise ValueError("Uma imagem selecionada possui rótulos conflitantes.")
                continue
            vistos[pixel_hash] = classe
            dados.append({"caminho": str(caminho), "classe": classe, "pixel_hash": pixel_hash})
            selecionadas += 1
            if selecionadas == QUANTIDADE_CLASSE:
                break
        if selecionadas != QUANTIDADE_CLASSE:
            raise ValueError(f"{classe}: apenas {selecionadas} imagens únicas; esperadas {QUANTIDADE_CLASSE}.")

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
    # Mesma entrada da API: cinza -> resize -> CLAHE -> RGB -> normalização [-1,1].
    gray, _ = decode_image(Path(caminho_img).read_bytes())
    return preprocess_gray(gray)


########################################
#   MODELO - TREINAMENTO E CRIAÇÃO
#######################################
epocas = 15
num_classes = 4
lote = 16


def modelo_treinar(x_treino, y_treino, x_validacao, y_validacao, epocas, num_classes, lote):
    # Rede CNN de base, mobile net, recebe imagens de dimensaão 224 altura/largura e 3 canais de cor
    # include_top = False: consigo prever minhas proprias camadas
    base = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet", name="backbone")
    # Congela o que o mobileNet já consegue identificar (bordas,sombras e texturas )
    # Bom deixar "congelada" para não perder o treinamento que o mobile net já tem sobre sombras e etc
    base.trainable = False

    # começa pela base já treinada
    # -GlobalAveragePooling2D:  transforma o volume da imagem em um vetor simples
    # Dropout(0.3), desliga 30% do que ele conhece do treino para evitar decorar os dados ao invés de aprender
    # Devolve a probabilidade de cada uma das classes
    modelo = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(name="pool"),
        layers.Dropout(0.3, name="dropout"),
        layers.Dense(num_classes, activation="softmax", name="classificacao")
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
    tf.keras.utils.set_random_seed(42)
    df_dividido = selecao_fotos(CLASSES)
    destino = ROOT / "models"
    destino.mkdir(exist_ok=True)
    pd.concat([frame.assign(particao=nome) for nome, frame in df_dividido.items()]).to_csv(
        destino / "divisao.csv", index=False)
    x_treino, y_treino = processar_conjunto(df_dividido["treino"])
    x_validacao, y_validacao = processar_conjunto(df_dividido["validacao"])
    x_teste, y_teste = processar_conjunto(df_dividido["teste"])
    print("Shapes|| Treino:", x_treino.shape, "| Val:", x_validacao.shape, "| Teste:", x_teste.shape)
    modelo = modelo_treinar(x_treino, y_treino, x_validacao, y_validacao, epocas, num_classes, lote)
    modelo.save(destino / "best_model.keras")
    metadata = {"schema_version": 2, "backend": "tensorflow-mobilenetv2", "classes": DISPLAY_CLASSES,
                "training_classes": CLASSES, "processing": PROCESSING}
    (destino / "best_model.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    avaliar_modelo(modelo, x_teste, y_teste, CLASSES, lote)
    print("Modelo salvo em models. Reinicie INICIAR.bat para classificar pela interface.")
