# Detección de señales de tráfico

[![Tecnologías](https://skillicons.dev/icons?i=py,opencv)](https://skillicons.dev)

Detección y clasificación de señales de tráfico en imagen y vídeo con un modelo YOLOv8 entrenado sobre un dataset de señales de Kaggle.

![Detección de señales de tráfico](docs/preview.jpg)

## Qué hace

- Prueba un YOLOv8 preentrenado y después lo entrena con un dataset de señales de tráfico.
- Valida el modelo con el conjunto de validación y hace predicciones sobre imágenes y vídeo.
- Incluye un script aparte que detecta colores y caras en tiempo real con la webcam (OpenCV).

## Resultados

Entrené un YOLOv8n (unos 3 millones de parámetros) durante 15 épocas en una GPU Tesla T4 de Kaggle, en unos 13 minutos. El dataset tiene 3.530 imágenes de entrenamiento y 801 de validación, con 15 clases: límites de velocidad, stop y semáforos en verde y en rojo.

| Métrica en validación | Valor |
|---|---|
| Precisión | 0,945 |
| Recall | 0,817 |
| mAP@0.5 | 0,894 |
| mAP@0.5:0.95 | 0,778 |
| Tiempo de inferencia | unos 2 ms por imagen (T4, 416 px) |

El mAP@0.5 sube desde 0,21 en la primera época y las pérdidas de validación siguen bajando al final, así que con más épocas todavía mejoraría.

![Pérdidas y métricas por época](docs/curvas-entrenamiento.jpg)

El stop (98 %) y el límite de 70 (95 %) casi nunca fallan. Lo más flojo son los semáforos: uno de cada tres, verde o rojo, se queda sin detectar. El límite de 90 también cuesta (58 %): a veces no lo detecta y a veces lo toma por el de 100.

![Matriz de confusión normalizada](docs/matriz-confusion.jpg)

## Cómo ejecutarlo

El notebook está pensado para Google Colab o Kaggle: instala sus dependencias en la primera celda y descarga el dataset.

```bash
# Script de webcam
pip install opencv-python imutils numpy
python reconocimiento.py            # o: python reconocimiento.py --video fichero.mp4
```

## Contenido

| Fichero | Qué es |
|---|---|
| `detección_de_señales_de_tráfico_con_yolov8.ipynb` | Entrenamiento, validación y predicciones con YOLOv8 |
| `reconocimiento.py` | Detección de colores y caras con OpenCV |
| `docs/` | Captura y gráficas del README, sacadas de las salidas del notebook. Si se reentrena, cambian las cifras y hay que rehacerlas |

---

Proyecto del Grado en Tecnología Digital y Multimedia (UPV). Forma parte de mi [portfolio](https://quique-such.github.io/portafolio/).
