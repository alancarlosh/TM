# Deteccion de tumores cerebrales con U-Net (segmentacion binaria)

Proyecto experimental para tesis: **Deteccion de tumores cerebrales con tecnicas de vision artificial**.

Este repositorio implementa un pipeline completo para segmentacion binaria (tumor vs fondo) con U-Net 2D usando el **Figshare Brain Tumor Dataset (Cheng)** en formato `.mat`.

## 1. Estructura del proyecto

- `src/config.py`: configuracion central.
- `src/data_loader.py`: carga de `.mat`, preprocesamiento y split por paciente.
- `src/model.py`: arquitectura U-Net 2D.
- `src/metrics.py`: Dice, IoU, Precision, Recall, Pixel Accuracy.
- `src/prepare_data.py`: indexacion y particiones train/val/test.
- `src/train.py`: entrenamiento (BCE + Dice), guardado de curvas y checkpoints.
- `src/evaluate.py`: evaluacion global y por tipo de tumor.
- `src/predict.py`: generacion de figuras cualitativas.
- `src/inference_api.py`: API FastAPI para inferencia y despliegue.
- `main.py`: atajo para ejecutar entrenamiento.
- `results/`: metricas, figuras y predicciones.

## 2. Requisitos

Python 3.10+ (recomendado 3.11).

Instalacion:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Organizacion del dataset

Colocar los `.mat` en:

```text
data/raw/
```

Se permite estructura interna por carpetas; el loader busca de forma recursiva.

## 4. Pipeline completo

### Paso A: Preparar datos y splits por paciente

```bash
python -m src.prepare_data --data-dir data/raw
```

Salida esperada:
- `data/processed/index.csv`
- `data/splits/splits.csv`
- `results/metrics/split_counts.csv`
- `results/metrics/split_counts_by_label.csv`

### Paso B: Entrenar U-Net

```bash
python -m src.train --data-dir data/raw --epochs 50 --batch-size 8 --lr 1e-4
```

Salida esperada:
- `checkpoints/unet_best.pt`
- `results/metrics/train_summary.json`
- `results/metrics/train_history.json`
- `results/figures/training_curves.png`
- `results/experiment_summary.txt`

### Paso C: Evaluar en test

```bash
python -m src.evaluate --split-file data/splits/splits.csv --model-file checkpoints/unet_best.pt
```

Salida esperada:
- `results/metrics/global_metrics.json`
- `results/metrics/metrics_by_tumor.csv`

### Paso D: Generar figuras de prediccion

```bash
python -m src.predict --split-file data/splits/splits.csv --model-file checkpoints/unet_best.pt --num-examples 20
```

Salida esperada:
- `results/predictions/*_pred.png`

Cada figura incluye:
- imagen original
- mascara real
- mascara predicha
- superposicion
- mapa de error

## 5. Metricas reportadas

El pipeline calcula automaticamente:
- Dice global
- IoU global
- Precision global
- Recall global
- Pixel Accuracy global
- Metricas por tipo de tumor (`meningioma`, `glioma`, `pituitary`)

No se incluyen metricas en este README porque dependen de la corrida real del entrenamiento y evaluacion.

## 6. Configuracion principal

Editar `src/config.py` para ajustar:
- resolucion (`image_size`)
- tamano de batch (`batch_size`)
- epocas (`num_epochs`)
- learning rate (`learning_rate`)
- pesos de perdida BCE/Dice (`bce_weight`, `dice_weight`)

## 7. Despliegue de inferencia

### Opcion local

```bash
uvicorn src.inference_api:app --host 0.0.0.0 --port 8000
```

Endpoint:
- `GET /health`
- `POST /segment` (recibe imagen, devuelve mascara binaria y ratio tumoral)

### Opcion con Docker

```bash
docker build -t brain-tumor-unet .
docker run -p 8000:8000 brain-tumor-unet
```

Nota: para inferencia, el archivo de modelo `checkpoints/unet_best.pt` debe existir dentro del contenedor.

## 8. Reproducibilidad para tesis

El repositorio deja guardado:
- configuracion del experimento (`train_summary.json`)
- curva de entrenamiento (`training_curves.png`)
- metricas globales y por tipo (`global_metrics.json`, `metrics_by_tumor.csv`)
- ejemplos visuales (`results/predictions/`)

Con esto se pueden redactar los capitulos de:
- Experimentos
- Analisis de resultados
- Conclusiones

## 9. Nota sobre el estado actual

Este entorno queda **listo para correr** entrenamiento/evaluacion/despliegue.
No se entreno en esta entrega, por lo que no se reportan resultados numericos aun.
# TM
