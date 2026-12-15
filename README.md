# Proyecto Final: "¿Qué hay en la olla?" — Olla Inteligente

Análisis de recetas y reseñas de Food.com para construir tres funcionalidades de producto:
1. **Detector de Postres** (Árboles de Decisión).
2. **Perfiles de Recetas** (Clustering con K-Means).
3. **Motor de Recomendación de Ingredientes** (Reglas de Asociación: Apriori / FP-Growth).

## Estructura del Repositorio

```text
Proyecto_machine_learning/
├── data/                  # CSV locales del dataset (ignorados en Git)
├── notebooks/             # Notebook final ejecutable de inicio a fin (.ipynb)
├── src/                   # Scripts auxiliares ligeros
├── outputs/
│   ├── figures/           # Gráficas exportadas (.png)
│   └── metrics/           # Tablas y métricas clave (.csv / .json)
├── docs/                  # Insumos para el informe ejecutivo PDF
├── .gitignore
├── requirements.txt
└── README.md
```

## Cómo ejecutar

1. Crear e instalar entorno virtual:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Descargar el dataset **Food.com Recipes and Interactions** (Kaggle) y ubicar en `data/`:
   - `data/RAW_recipes.csv`
   - `data/RAW_interactions.csv`
3. Ejecutar el notebook en `notebooks/olla_inteligente.ipynb` de inicio a fin (*Kernel -> Restart & Run All*).