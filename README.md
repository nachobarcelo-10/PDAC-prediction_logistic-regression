# Regresión logística para PDAC

Proyecto con dos scripts para análisis exploratorio y modelado logístico orientado a detección de cáncer de páncreas (PDAC) usando el dataset **Debernardi et al 2020**.

## Contenido

- `pancreas_feature_screening.py`  
  Homogeneiza datos, calcula métricas de calidad/selección de variables y exporta reportes CSV + reporte `.tex`.

- `logistic_pancreas_models.py`  
  Entrena y evalúa 3 modelos de regresión logística (split estratificado 80/20) y guarda métricas, coeficientes y gráficos.

## Requisitos

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels
```

## Configuración previa (importante)

Ambos scripts tienen rutas absolutas en constantes al inicio del archivo.  
Antes de ejecutar, ajusta estas rutas a tu máquina:

- En `pancreas_feature_screening.py`:
  - `SOURCE_CSV`
  - `BASE_DIR`
  - `OUTPUT_DIR`

- En `logistic_pancreas_models.py`:
  - `DATA_PATH`
  - `OUTPUT_DIR`

## Ejecución

```bash
python pancreas_feature_screening.py
python logistic_pancreas_models.py
```

## Salidas esperadas

### `pancreas_feature_screening.py`
- `debernardi_2020_homogeneous.csv`
- `missingness_report.csv`
- `numeric_feature_screening.csv`
- `categorical_feature_screening.csv`
- `numeric_feature_score_ranking.csv`
- `selected_features_for_modeling.csv`
- `pancreas_variable_analysis_report.tex`

### `logistic_pancreas_models.py`
- `resultados_resumen.csv`
- `resultados_coeficientes.csv`
- `roc_curves.png`
- `recall_comparison.png`
- `prob_distributions.png`

## Nota

El dataset está incluido en este repositorio como `Debernardi et al 2020 data (1).csv`. Aun así, debes ajustar las rutas de configuración de los scripts para que apunten correctamente a los archivos en tu entorno local.
