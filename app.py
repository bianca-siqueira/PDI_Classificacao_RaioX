"""Backend PulmoScan: processamento, modelo Keras e API em um único arquivo.

Execute python app.py para abrir o servidor local. TensorFlow só é carregado
quando existe um modelo; a interface funciona com as dependências básicas.
"""
from pathlib import Path
from contextlib import asynccontextmanager
import json
import os
import threading
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

# PROCESSAMENTO DE IMAGENS
from dataclasses import asdict, dataclass
from io import BytesIO
import base64
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

METHODS = {"basic": "Padronização básica", "equalize": "Equalização global", "clahe": "CLAHE"}
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000


@dataclass(frozen=True)
class ProcessingConfig:
    method: str = "clahe"
    clip_limit: float = 2.0
    tile_grid: int = 8
    image_size: int = 224
    max_edge: int = 1024

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError("Método de processamento inválido.")
        if not 0.5 <= self.clip_limit <= 8.0 or not 2 <= self.tile_grid <= 16:
            raise ValueError("Parâmetros CLAHE fora do intervalo permitido.")
        if self.image_size != 224 or self.max_edge != 1024:
            raise ValueError("Este projeto utiliza entrada de 224 px e limite de 1024 px.")

    def to_dict(self):
        return asdict(self)


def decode_image(data: bytes):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Envie uma imagem PNG ou JPEG de até 12 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("Formato não suportado. Utilize PNG ou JPEG de 8 bits.")
                if image.width * image.height > MAX_PIXELS or min(image.size) < 32:
                    raise ValueError("Utilize uma imagem de pelo menos 32 px e até 20 megapixels.")
                if image.mode in {"I", "F"} or image.mode.startswith("I;16"):
                    raise ValueError("O MVP aceita PNG/JPEG de 8 bits. DICOM e imagens de 16 bits exigem conversão apropriada.")
                image = ImageOps.exif_transpose(image)
                dimensions = {"width": image.width, "height": image.height}
                if "A" in image.getbands() or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    white = Image.new("RGBA", rgba.size, "white")
                    image = Image.alpha_composite(white, rgba)
                gray = np.asarray(image.convert("L")).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Não foi possível ler a imagem. Verifique o arquivo PNG/JPEG.") from exc
    return gray, dimensions


def standardize(gray, max_edge=1024):
    h, w = gray.shape
    if max(h, w) > max_edge:
        scale = max_edge / max(h, w)
        gray = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return gray


def enhance(gray, config):
    gray = standardize(gray, config.max_edge)
    if config.method == "equalize":
        return cv2.equalizeHist(gray)
    if config.method == "clahe":
        return cv2.createCLAHE(clipLimit=config.clip_limit, tileGridSize=(config.tile_grid, config.tile_grid)).apply(gray)
    return gray.copy()



def encode_png(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def statistics(gray):
    hist = np.bincount(gray.ravel(), minlength=256)
    p = hist[hist > 0] / gray.size
    return {"mean": round(float(gray.mean()), 2), "std": round(float(gray.std()), 2),
            "entropy": round(float(-(p * np.log2(p)).sum()), 3), "histogram": hist.tolist()}


def analyze(gray, config):
    original = standardize(gray, config.max_edge)
    processed = enhance(gray, config)
    return {"original": encode_png(original), "processed": encode_png(processed),
            "before": statistics(original), "after": statistics(processed), "config": config.to_dict()}


def synthetic_example():
    """Fantoma matemático para testar o processamento; não é exame de paciente."""
    size = 640
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    image = 25 + 120 * np.exp(-((x / .78)**4 + (y / .98)**4))
    for cx in [-.31, .31]:
        lung = ((x-cx)/.25)**2 + ((y+.04)/.65)**2
        image -= 75 * np.exp(-lung**3)
    image += 60 * np.exp(-((x/.075)**2 + (y/.9)**6))
    image += 42 * np.exp(-(((x-.08)/.2)**2 + ((y-.28)/.28)**2))
    for cy in np.linspace(-.65, .58, 10):
        arc = cy + .18 * (x/.72)**2
        image += 12 * np.exp(-((y-arc)/.012)**2) * (np.abs(x) < .7)
    rng = np.random.default_rng(42)
    image += rng.normal(0, 2, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)

# ENTRADA DO MODELO DO GRUPO
# Ordem das classes do treinamento original do grupo.
CLASSES = ["Covid", "Normal", "Outros", "Viral Pneumonia"]
DISPLAY_CLASSES = ["COVID-19", "Normal", "Outros", "Pneumonia viral"]
PROCESSING = {"method": "clahe", "clip_limit": 2.0, "tile_grid": 8,
              "image_size": 224, "pipeline": "resize_then_clahe",
              "normalization": "mobilenet_v2_minus1_plus1"}


def preprocess_gray(gray, method="clahe"):
    """Preserva resize -> CLAHE do grupo; MobileNet recebe pixels em [-1, 1]."""
    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    if method == "clahe":
        pixels = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(resized)
    elif method == "equalize":
        pixels = cv2.equalizeHist(resized)
    elif method == "basic":
        pixels = resized
    else:
        raise ValueError("Método desconhecido.")
    rgb = cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB).astype(np.float32)
    return rgb / 127.5 - 1., resized, pixels


# MODELO E GRAD-CAM
class Predictor:
    def __init__(self, path):
        self.path = Path(path)
        self.model = None
        self.error = None
        self.config = None
        self.lock = threading.Lock()
        if self.path.exists():
            try:
                metadata = json.loads(self.path.with_suffix(".json").read_text(encoding="utf-8"))
                config = metadata["processing"]
                if (metadata.get("schema_version") != 2 or metadata.get("backend") != "tensorflow-mobilenetv2"
                    or metadata.get("classes") != DISPLAY_CLASSES or metadata.get("training_classes") != CLASSES
                    or config.get("method") not in {"basic", "equalize", "clahe"}
                    or {**config, "method": "clahe"} != PROCESSING):
                    raise ValueError("Metadados incompatíveis.")
                import tensorflow as tf
                model = tf.keras.models.load_model(self.path, compile=False, safe_mode=True)
                if tuple(model.input_shape[1:]) != (224,224,3) or model.output_shape[-1] != 4:
                    raise ValueError("Dimensões incompatíveis.")
                for name in ["backbone", "pool", "dropout", "classificacao"]:
                    model.get_layer(name)
                self.config = config
                self.model = model
            except Exception as exc:
                self.error = f"Modelo Keras não carregado: {type(exc).__name__}. Confira o par .keras/.json e as dependências."

    def status(self):
        return {"available": self.model is not None, "backend": "tensorflow-mobilenetv2",
            "message": self.error or ("MobileNetV2 treinada carregada." if self.model is not None else "Modelo ainda não treinado."),
            "classes": DISPLAY_CLASSES, "processing": self.config if self.model is not None else None}

    def predict(self, gray):
        if self.model is None:
            return None
        import tensorflow as tf
        values, _, pixels = preprocess_gray(gray, self.config["method"])
        with self.lock:
            with tf.GradientTape() as tape:
                # Observa a saída do backbone congelado e aplica a mesma cabeça do modelo.
                activation = self.model.get_layer("backbone")(values[None], training=False)
                tape.watch(activation)
                pooled = self.model.get_layer("pool")(activation)
                dropped = self.model.get_layer("dropout")(pooled, training=False)
                scores_tensor = self.model.get_layer("classificacao")(dropped)
                predicted = int(tf.argmax(scores_tensor[0]).numpy())
                target = scores_tensor[:, predicted]
            gradients = tape.gradient(target, activation)
            weights = tf.reduce_mean(gradients, axis=(1,2), keepdims=True)
            cam = tf.nn.relu(tf.reduce_sum(weights*activation, axis=-1))[0].numpy()
            scores = scores_tensor.numpy()[0]
        cam = cv2.resize(cam, (224,224))
        cam -= cam.min()
        cam /= max(float(cam.max()), 1e-8)
        stops = np.array([[15,44,61], [84,122,110], [212,200,181], [196,147,106]], dtype=float)
        indexes = np.clip(cam*3, 0, 2.999)
        low = indexes.astype(int); alpha = (indexes-low)[...,None]
        colors = stops[low]*(1-alpha)+stops[low+1]*alpha
        overlay = np.clip(pixels[...,None]*.65+colors*.35, 0,255).astype(np.uint8)
        return {"class": DISPLAY_CLASSES[predicted],
            "scores": {name: round(float(value),6) for name,value in zip(DISPLAY_CLASSES,scores)},
            "heatmap": encode_png(overlay), "input": encode_png(pixels), "processing": self.config,
            "note": "Escores não calibrados. Grad-CAM indica influência na classificação, não localização confirmada de lesões."}

# API E FRONTEND
ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app):
    path = Path(os.environ.get("PULMOSCAN_MODEL", str(ROOT / "models/best_model.keras")))
    app.state.predictor = Predictor(path)
    yield


app = FastAPI(title="PulmoScan", version="2.1.0-enxuta", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "web/index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
def status():
    return {"model": app.state.predictor.status(), "version": "2.1.0-enxuta", "stores_uploads": False}


async def get_image(file, example):
    if example:
        if file is not None:
            raise HTTPException(422, "Escolha um arquivo ou o exemplo sintético.")
        gray = synthetic_example()
        return gray, {"width": 640, "height": 640}, "fantoma-sintetico.png"
    if file is None:
        raise HTTPException(422, "Selecione uma imagem.")
    try:
        content = await file.read(MAX_BYTES + 1)
        gray, dimensions = await run_in_threadpool(decode_image, content)
        return gray, dimensions, Path(file.filename or "imagem.png").name
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        await file.close()


@app.post("/api/analyze")
async def analyze_image(file: UploadFile | None = File(None), example: bool = Form(False),
                        method: str = Form("clahe"), clip_limit: float = Form(2), tile_grid: int = Form(8),
                        classify: bool = Form(False)):
    try:
        config = ProcessingConfig(method=method, clip_limit=clip_limit, tile_grid=tile_grid)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    gray, dimensions, name = await get_image(file, example)
    result = await run_in_threadpool(analyze, gray, config)
    prediction = None
    if classify and not example:
        prediction = await run_in_threadpool(app.state.predictor.predict, gray)
    return {**result, "filename": name, "dimensions": dimensions, "synthetic": example,
            "prediction": prediction, "model": app.state.predictor.status()}


@app.get("/api/example")
def example_image():
    buffer = BytesIO()
    Image.fromarray(synthetic_example()).save(buffer, format="PNG")
    return Response(buffer.getvalue(), media_type="image/png")


if __name__ == "__main__":
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser(description="Inicia o PulmoScan local.")
    parser.add_argument("--port", type=int, default=8001, help="Porta local (padrão: 8001).")
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
