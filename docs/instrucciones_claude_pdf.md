# Instrucciones y Contenido Verificado para el Informe Ejecutivo en PDF — *Olla Inteligente*

> **Objetivo del documento:** Compilar un **informe ejecutivo técnico en PDF de máximo 6 páginas exactas** dirigido al **equipo de producto de *Olla Inteligente***, presentando los resultados reales extraídos de la ejecución completa del proyecto sobre el dataset Food.com (`notebooks/olla_inteligente.ipynb` y `outputs/`).

---

## 1. Especificaciones de Diseño, Maquetación y Reglas Estrictas

- **Extensión estricta:** **Máximo 6 páginas** (1 página por sección principal según la estructura inferior; prohibido desbordar a una 7.ª página).
- **Formato y Tipografía:** Tamaño Carta (Letter) o A4, márgenes de **`1.8 cm`**, interlineado **`1.15`**, tipografía sans-serif moderna (**Inter** o **Roboto**).
- **Paleta de colores:** Sobria y ejecutiva — Azul marino (`#1B365D`) para encabezados y bordes de tabla, gris pizarra (`#334155` / `#64748B`) para cuerpo y subtítulos, fondo claro (`#F8FAFC`) en tarjetas de KPI, y acento sutil ámbar/teal (`#0F766E` / `#D97706`) para destacar hallazgos.
- **Estilo del contenido:**
  - Prohibido incluir bloques largos de código Python o volcados crudos de consola.
  - Usar tablas compactas, tarjetas de métricas clave (KPIs) y prosa ejecutiva orientada a decisiones de producto.
  - Incrustar directamente las gráficas exportadas en `outputs/figures/` ajustando su ancho para respetar el límite de 1 página por bloque.

---

## 2. Estructura Obligatoria Página por Página (con Datos Reales Verificados)

### Página 1 — Portada Compacta, Contexto y Preparación de Datos (Parte 0)

- **Encabezado compacto (sin portada aislada):**
  - **Título:** *Olla Inteligente: Motor Analítico de Recetas, Segmentación y Recomendación de Ingredientes*
  - **Subtítulo:** Informe Ejecutivo para el Equipo de Producto — Dataset Food.com
  - **Integrantes:** `[Completar nombres de los integrantes del equipo]` | **Fecha:** Diciembre 2026
- **Objetivo del producto:** Transformar el catálogo histórico de Food.com en tres capacidades listas para producto: (1) etiquetado automático de postres sin depender de tags manuales, (2) segmentación nutricional/operativa del recetario en perfiles accionables, y (3) recomendación inteligente de ingredientes complementarios en tiempo real.
- **Tabla de Limpieza y Cobertura (`outputs/metrics/parte0_resumen_limpieza.csv`):**

| Etapa / Métrica | Valor Real | Criterio de Decisión |
| :--- | :--- | :--- |
| Recetas crudas (`RAW_recipes.csv`) | **231,637** | Parseo seguro con `ast.literal_eval` (`tags`, `ingredients`, 7 vars. `nutrition`) |
| Recetas limpias retenidas | **227,508 (98.22%)** | `0 < minutes <= 1,440` ($P_{99}=903.9$, máx. crudo `2.14e9`), `0 < calories <= 5,000` ($P_{99}=3,517$, máx. crudo `434,360`), `n_steps > 0`, `n_ingredients > 0` |
| Vocabulario de ingredientes | **14,768 únicos** | Normalización (`.lower()`, `.strip()`, sin puntuación); **1,815** aparecen en $\ge 100$ recetas |
| Interacciones válidas (`rating > 0`) | **1,071,520 / 1,132,367** | Exclusión de `60,847` registros con `rating == 0` (comentarios sin puntuación) |
| Recetas con calificación válida | **222,628 (97.86%)** | `left join` por `recipe_id`; **50,188** recetas tienen $\ge 5$ reseñas |

- **Visualizaciones a incrustar (lado a lado, compactas):**
  1. `outputs/figures/fig01_distribucion_calorias_tiempo.png` — Evidencia la corrección de la asimetría extrema y errores de captura en `minutes` y `calories` (escala $\log_{10}$).
  2. `outputs/figures/fig02_top20_ingredientes.png` — Muestra la dominancia de básicos universales (`salt` 37.0%, `butter` 23.7%, `sugar` 19.0%, `onion` 17.0%, `water` 15.0%), anticipando la necesidad de filtrar reglas triviales en el recomendador.
- *Nota breve en pie de página:* `fig03_top20_tags.png` confirma prevalencia de etiquetas estructurales (`preparation` 99.5%, `time-to-make` 97.2%) y `fig04_complejidad_vs_calificacion.png` muestra que la mediana de calificación se mantiene estable (~4.75–4.80) sin penalización fuerte por número de pasos o ingredientes.

---

### Página 2 — Funcionalidad 1: Detector Automático de Postres (Parte 1)

- **Diseño sin fuga de datos (*data leakage*):**
  - **Target:** `es_postre = 1` si `'desserts'` está en `tags` (**41,941 postres = 18.43%**; **185,567 no postres = 81.57%**).
  - **Predictores (160 variables):** 7 variables nutricionales + `minutes`, `n_steps`, `n_ingredients` + matriz binaria (`0/1`) de los **Top 150 ingredientes más frecuentes**, elegidos por cubrir el **58.41%** de todas las apariciones de ingredientes del corpus (frente a 51.89% con Top 100 y 63.18% con Top 200). **Cero variables derivadas de `tags`.**
  - **Partición:** 80/20 estratificada (`182,006` train / `45,502` test).
- **KPIs del Modelo Optimizado (`GridSearchCV`, 5-fold `StratifiedKFold`, `scoring='f1'`):**
  - Hiperparámetros óptimos: `criterion='gini'`, `max_depth=16`, `min_samples_leaf=10` (F1 CV 5-fold: **0.7697**).
  - Métricas en Test (`parte1_metricas_postres.csv`): **Accuracy = 91.42%**, **Precision (Postre) = 0.7660**, **Recall (Postre) = 0.7696**, **F1-score (Postre) = 0.7678** (vs. árbol base `depth=3`: Accuracy 88.05%, F1 0.6811).
- **3 Reglas Clave Extraídas del Árbol Base (`max_depth=3`, `fig05_arbol_base_depth3.png`):**
  1. **Regla Salada Dominante (Hoja 1):** `sugar_pdv <= 62.50 AND ing_vanilla <= 0.50 AND ing_vanilla extract <= 0.50` $\Rightarrow$ **No Postre** (`samples = 128,097`, `value = [121,247; 6,850]`, $P(\text{Postre}) = 5.35\%$).
  2. **Regla Vainilla Bajo Proteína (Hoja 3):** `sugar_pdv <= 62.50 AND ing_vanilla > 0.50 AND protein_pdv <= 4.50` $\Rightarrow$ **Postre** (`samples = 1,940`, `value = [216; 1,724]`, $P(\text{Postre}) = 88.87\%$).
  3. **Regla Dulce + Grasa Saturada (Hoja 6):** `sugar_pdv > 62.50 AND protein_pdv <= 32.50 AND saturated_fat_pdv > 10.50` $\Rightarrow$ **Postre** (`samples = 24,227`, `value = [7,649; 16,578]`, $P(\text{Postre}) = 68.43\%$).
- **Visualizaciones a incrustar (en grilla de 2 o 3):**
  1. `outputs/figures/fig06_curva_overfitting.png` — Muestra cómo con `max_depth=None` el árbol memoriza train (`F1 = 0.9999`) pero cae en test (`F1 = 0.7276`), mientras `max_depth` entre 10 y 16 + `min_samples_leaf=10` controla la varianza.
  2. `outputs/figures/fig07_matriz_confusion_postres.png` — `35,142` VN, `1,972` FP, `1,933` FN, `6,455` VP (equilibrio notable entre precisión y recall).
  3. `outputs/figures/fig08_top10_importancia_postres.png` — `sugar_pdv` (0.3577), `protein_pdv` (0.1237), `saturated_fat_pdv` (0.1041), `ing_vanilla` (0.0821), `ing_vanilla extract` (0.0614) y `sodium_pdv` (0.0521) explican casi el 78% de las decisiones.

---

### Página 3 — Funcionalidad 2: Perfiles de Recetas con K-Means (Parte 2)

- **Ingeniería y Preprocesamiento:** 13 variables (10 base + 3 ratios: `calories_per_ingredient`, `minutes_per_step`, `sugar_to_protein_ratio`). Se aplicó `np.log1p()` a las **12 variables con sesgo $> 1.0$** (todas excepto `n_ingredients`, sesgo `0.76`) y estandarización `StandardScaler()`.
- **Selección Justificada de $k = 5$:** En la evaluación $k \in [2, 12]$ (`fig09_codo_silueta_kmeans.png`), $k=5$ marca el codo claro de reducción de inercia (`1,701,221.08`) junto con un **pico local del coeficiente de silueta (`0.1511`)** sobre muestra de 10,000 recetas (superando a $k=4$ con `0.1452` y $k=6$ con `0.1387`), generando segmentos altamente accionables para UX.
- **Tabla de Perfiles Reales (Medianas en Escala Original) y Cruce Externo (`parte2_centroides_clusters.csv`):**

| Cluster | Nombre Comercial | Recetas (%) | Kcal | Azúcar (%VD) | Prot. (%VD) | Minutos | Rating Prom. | % Postres | % Healthy |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Platos Contundentes y Alta Energía** | 47,899 (21.1%) | 731.0 | 38.0 | 63.0 | 50.0 | 4.585 | 14.29% | 9.30% |
| **1** | **Repostería y Antojos Dulces** | 45,301 (19.9%) | 297.3 | 100.0 | 8.0 | 40.0 | **4.596** | **53.51%** | 22.21% |
| **2** | **Express y Ligero** | 40,245 (17.7%) | 87.5 | 16.0 | 3.0 | **20.0** | 4.587 | 19.77% | **26.60%** |
| **3** | **Cocina Diaria Salada y Balanceada** | 74,873 (32.9%) | 292.0 | 11.0 | 28.0 | 30.0 | 4.579 | 1.71% | 14.64% |
| **4** | **Cocción Lenta y Elaborada** | 19,190 (8.4%) | 359.0 | 23.0 | 38.0 | **227.5** | 4.529 | 8.44% | 18.32% |

- **Ejemplos representativos (cercanos al centroide):** Cl. 0: *macaroni and beef*, *bolognese risotto*; Cl. 1: *chocolate chip eggnog muffins*, *banana surprise cupcakes*; Cl. 2: *berber carrots*, *green beans with lemon*; Cl. 3: *tuna melt sandwiches*, *southwestern spinach salad*; Cl. 4: *mom s stew*, *the only cabbage rolls*.
- **Estabilidad y PCA:** Repitiendo K-Means con semillas `{42, 123, 999}`, la inercia varía $< 0.002\%$ (`1.7012e6`) y el índice Rand ajustado es **`ARI = 0.9599` (42 vs 123)**, **`0.9615` (42 vs 999)** y **`0.9980` (123 vs 999)**.
- **Visualizaciones a incrustar:** `outputs/figures/fig09_codo_silueta_kmeans.png` y `outputs/figures/fig10_pca_clusters.png` (PCA 2D retiene **57.20%** de varianza: PC1 `38.92%` + PC2 `18.29%`).

---

### Página 4 — Funcionalidad 3: Motor de Recomendación de Ingredientes (Parte 3)

- **Matriz Transaccional y Rendimiento:** Matriz dispersa `227,508 recetas x 1,815 ingredientes` (`freq >= 100`). En `fig11_apriori_vs_fpgrowth_tiempos.png`, con `min_support=0.015` (283 itemsets), Apriori tardó `0.83s` vs `3.04s` de FP-Growth; pero al bajar a `min_support=0.005` (1,545 itemsets), **FP-Growth (`6.21s`) superó a Apriori (`6.99s`)** por evitar la generación explosiva de candidatos.
- **Evaluación de Umbrales (`parte3_umbrales_resumen.csv`):**
  - *Restrictiva* `(0.03, 0.40)`: 100 itemsets, 42 reglas (solo básicos genéricos, `lift_max = 4.275`).
  - *Equilibrada* `(0.01, 0.30)`: 538 itemsets, 671 reglas (`lift_max = 13.793`).
  - *Específica* **`(0.005, 0.25)` (seleccionada)**: 1,545 itemsets, **2,846 reglas** (`lift_max = 22.161`, `lift_mediano = 3.646`), captura ingredientes clave de cocinas específicas (`jalapeno`, `corn`, `black beans`).
- **Top Reglas por `lift` e Interpretación (`parte3_top15_reglas_lift.csv`):**
  1. `ground coriander -> ground cumin` (`supp=0.0053`, `conf=0.595`, **`lift=22.161`**): dupla clásica de curries y cocina especiada.
  2. `dried basil <-> dried oregano` (`supp=0.0056`, `conf=0.399/0.267`, **`lift=18.892`**): base aromática mediterránea/italiana.
  3. `ground nutmeg -> ground cinnamon` (`supp=0.0059`, `conf=0.462`, **`lift=15.563`**): especias cálidas de repostería otoñal.
  4. `sesame oil -> soy sauce` (`supp=0.0072`, `conf=0.559`, **`lift=14.695`**): núcleo umami de cocina asiática.
  5. `baking powder + buttermilk -> baking soda` (`supp=0.0058`, `conf=0.788`, **`lift=13.082`**): química de leudado ácido-base en horneado.
- **Control de Reglas Triviales:** Reglas como `ground beef + onion -> salt` (`conf=0.481`, `lift=1.300`) o `butter + onion -> salt` (`conf=0.474`, `lift=1.280`) exhiben alta confianza únicamente por la frecuencia base $P(\text{salt}) = 37.0\%$, pero un `lift` cercano a $1.0$ delata casi independencia. Además, en `recomendar()` se restringió a consecuentes de tamaño 1 para evitar que `salt` heredara el `lift` de reglas conjuntas (`{salt, vanilla}`).
- **Pruebas del Recomendador en 4 Cocinas (`parte3_pruebas_recomendador.csv`):**
  - *Italiana* (`tomatoes, garlic, olive oil, basil`): `garlic cloves` (`lift 2.651`), `onion` (`1.990`), `salt` (`1.159`).
  - *Mexicana* (`black beans, corn, jalapeno, cumin`): `chili powder` (**`lift 11.101`**), `garlic cloves` (`2.759`), `onion` (`2.292`), `olive oil` (`2.012`), `salt` (`1.316`).
  - *Repostería* (`flour, sugar, butter, eggs`): `vanilla` (**`lift 7.633`**), `baking soda` (`6.998`), `baking powder` (`6.497`), `all-purpose flour` (`3.374`), `milk` (`2.912`).
  - *Asiática* (`soy sauce, ginger, garlic, sesame oil`): `olive oil` (`2.224`), `onion` (`1.778`), `salt` (`1.130`) — **hallazgo clave**: globalmente `garlic` arrastra `olive oil` occidental, motivando la segmentación por cocina del Reto 3.
- **Visualización a incrustar:** `outputs/figures/fig11_apriori_vs_fpgrowth_tiempos.png`.

---

### Página 5 — Retos Opcionales y Valor Agregado (+10%)

- **Reto Parte 1 (+5%) — Clasificación Multiclase de 5 Cocinas (`reto1_metricas_cocinas.csv`):**
  - Subconjunto exclusivo (recetas con exactamente 1 tag entre las 5 cocinas): **27,181 recetas** (`asian`: 10,899; `italian`: 7,145; `mexican`: 6,563; `greek`: 2,156; `indian`: 418 — baja cantidad porque Food.com suele etiquetar recetas indias también como `asian`).
  - Usando **exclusivamente los Top 200 ingredientes binarios** (`max_depth=20`, `min_samples_leaf=5`), sobre 5,437 recetas de test se logra **Accuracy = 72.76%** y **Weighted F1 = 71.98%** (`asian` F1 = 0.7575, `italian` F1 = 0.7426, `mexican` F1 = 0.7142, `greek` F1 = 0.5719, `indian` F1 = 0.2000).
  - **Pares más confundidos (`fig12_matriz_confusion_cocinas.png`):** `greek` se confunde con `italian` (`100/431` recetas, por compartir base mediterránea: `olive oil`, `garlic`, `oregano`, `lemon juice`) y con la clase mayoritaria `asian` (`131/431`), mientras `indian` cae en `asian` (`61/84`) por desbalance severo y especias compartidas (`garlic`, `ginger`, `cumin`).
- **Reto Parte 3 (+5%) — Reglas por Cocina: `italian` vs. `mexican` (`reto3_italian_vs_mexican.csv`):**
  - Con `min_support=0.02` y `min_confidence=0.30`: **Italiana** (`7,294` recetas) produce **253 reglas** y **Mexicana** (`6,609` recetas) produce **136 reglas**.
  - **Contraste ante un mismo ingrediente base (`tomatoes` y `garlic`):**
    - En **Italiana**, `tomatoes` dispara `olive oil` (`conf=51.1%`, `lift=1.308`), `garlic cloves` (`33.9%`) y `parmesan cheese` (`32.0%`); `garlic` dispara `olive oil` (`52.5%`) y `parmesan cheese` (`40.8%`).
    - En **Mexicana**, ni `tomatoes` ni `garlic` disparan queso parmesano ni aceite de oliva: ambos disparan principalmente `onion` (`conf=41.6%`, `lift=1.376` y `conf=44.7%`, `lift=1.479`), mientras las reglas de mayor `lift` son `lettuce -> tomatoes` (`3.40`), `dried oregano -> ground cumin` (`3.38`) y `paprika -> chili powder` (`3.28`).
  - **Impacto en producto:** Entrenar reglas segmentadas por cocina evita recomendaciones culturalmente incoherentes (como sugerir `olive oil` en un plato asiático).
- **Visualizaciones a incrustar:** `outputs/figures/fig12_matriz_confusion_cocinas.png` y `outputs/figures/fig13_reglas_italian_vs_mexican.png`.

---

### Página 6 — Conclusiones, Limitaciones y Declaración de Uso de IA

- **Tabla Maestra de Decisiones de Producto:**

| Decisión Técnica / Modelo | Evidencia Cuantitativa en Datos | Impacto Directo en *Olla Inteligente* |
| :--- | :--- | :--- |
| Filtrado estricto de outliers y `rating == 0` | Retiene **98.22%** (`227,508`) y depura `60,847` reseñas nulas | Evita promedios engañosos y tiempos corruptos (`2.14e9` min) en filtros de usuario |
| Detector de Postres sin `tags` (`max_depth=16, min_samples_leaf=10`) | **F1 = 0.7678**, **Accuracy = 91.42%** usando nutrición + Top 150 ing. | Auto-etiqueta recetas nuevas sin tags manuales confiando en `sugar_pdv` y `vanilla` |
| Segmentación K-Means con $k=5$ (`log1p` + `StandardScaler`) | Pico local silueta (`0.1511`), **ARI > 0.959** entre semillas | Habilita 5 colecciones curadas en la app (*Express y Ligero*, *Repostería*, *Cocción Lenta*, etc.) |
| Recomendador FP-Growth `(0.005, 0.25)` + filtro `len(consequents)==1` | `2,846` reglas en `6.21s`; elimina sesgo de `salt` en reglas múltiples | Sugerencias precisas en carrito/despensa (ej. `chili powder` `lift=11.1`, `vanilla` `lift=7.6`) |
| Reglas contextuales por cocina (Reto 3) | `italian` (253 reglas) vs. `mexican` (136 reglas) divergen en `tomatoes`/`garlic` | Reemplazar el grafo global por grafos por cocina mejora la pertinencia gastronómica |

- **Limitaciones del Dataset y Próximos Pasos:**
  1. **Sin cantidades ni unidades por ingrediente:** El grafo trata igual `1 pizca` que `2 tazas` de azúcar o harina (mitigable en producción con NLP sobre pasos o cantidades).
  2. **Cobertura desigual de reseñas y sinónimos:** Un **2.14%** de recetas no tiene calificaciones válidas y solo el **22.06%** tiene $\ge 5$ reseñas; además persisten variantes léxicas (`garlic` vs. `garlic cloves`, `egg` vs. `eggs`, `flour` vs. `all-purpose flour`) que fragmentan soporte en reglas.
  3. **Etiquetas solapadas y desbalance:** Tags jerárquicos (`indian` contenido dentro de `asian`) reducen muestras exclusivas (`418` recetas indias) y limitan el recall multiclase sin técnicas de balanceo o ensambles.

- **Declaración Explícita de Uso de Herramientas de IA:**
  - *Herramientas utilizadas:* Asistente de codificación con IA (Gemini / Antigravity) como apoyo para estructurar el repositorio, depurar la sintaxis de `pandas`, `scikit-learn` y `mlxtend`, y redactar la síntesis ejecutiva.
  - *Qué se consultó:* Optimización de memoria mediante matrices dispersas (`TransactionEncoder(sparse=True)`), extracción programática de reglas raíz-hoja en `DecisionTreeClassifier`, diagnóstico de sesgo/varianza y manejo de consecuentes unitarios en `association_rules`.
  - *Cómo se validó:* Todo el código fue ejecutado de inicio a fin localmente sobre los archivos reales `RAW_recipes.csv` y `RAW_interactions.csv` en `notebooks/olla_inteligente.ipynb` con semilla fija (`RANDOM_STATE = 42`), verificando manualmente la ausencia de *data leakage*, las métricas exportadas en `outputs/metrics/` y la coherencia visual de las 13 gráficas en `outputs/figures/`.
