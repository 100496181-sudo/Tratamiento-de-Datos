# Clasificación temática de proyectos H2020 con CORDIS

Proyecto final de Tratamiento de Datos.

Dado el resumen en inglés de un proyecto H2020, queremos predecir su disciplina científica según EuroSciVoc. Comparamos modelos que leen el resumen y, en la extensión, medimos cuánto aportan los datos de la ficha del proyecto, como el coste y la duración.

[Resultados](#resultados-y-discusión) · [Extensión](#extensión) · [Conclusiones](#conclusiones) · [Cómo reproducirlo](#reproducción)

## Problema y etiquetas

EuroSciVoc organiza las disciplinas en áreas generales (nivel 1) y subáreas (nivel 2). Para asignar una única subárea a cada proyecto, recorremos su lista de códigos y tomamos el primero que permite obtener una categoría válida de nivel 2. Guardamos también las categorías alternativas y el área general del código elegido para analizar errores y repetir la clasificación en nivel 1.

De 35,378 proyectos y 19 variables se conservan **31,982** (90.4008 %), con **39 clases de nivel 2** y **6 de nivel 1**. Se excluyen 3396 sin etiqueta válida y 0 sin texto. [Auditoría completa](results/data_audit.json).

El punto de control se reconcilia con la regla escrita. Al mirar solo el primer código se conservan 31,951 proyectos (90.3132 %). Al recorrer la lista hasta el primer código con nivel 2 se recuperan 31 adicionales. La taxonomía suministrada tiene 1,013 filas y 3 códigos ausentes.

Entre los proyectos utilizados, el 32.23 % tiene una única categoría distinta de nivel 2 y el 47.23 % una única raíz. La etiqueta única simplifica un fenómeno multitemático y limita la interpretación del error.

## Exploración

La clase mayoritaria es **biological sciences**, con el 10.83 % del conjunto. La relación entre la mayor y la menor clase es 384.9:1. La menor tiene 9 proyectos.

![Distribución de categorías](results/figures/classes_l2.png)

La **exactitud** (*accuracy*) es la proporción de proyectos que el modelo clasifica correctamente. El **F1** de cada categoría combina la proporción de sus predicciones que son correctas (*precision*) y la proporción de sus casos reales que se detectan (*recall*). El **macro-F1** es la media de esos F1 y da el mismo peso a cada categoría. Lo usamos como métrica principal porque también refleja el rendimiento en las categorías poco frecuentes.

La mediana de longitud es 276 palabras y el percentil 95, 307. El análisis de términos y los ejemplos se obtienen únicamente de entrenamiento.

![Longitud de resúmenes](results/figures/summary_length.png)

![Proyectos por año](results/figures/projects_year.png)

![Proyectos por país coordinador](results/figures/projects_country.png)

![Nube de palabras de entrenamiento](results/figures/wordcloud.png)

[Términos frecuentes](results/frequent_terms.csv) y [ejemplos por clase](results/training_examples.csv).

### Variables y valores ausentes del Excel

| Variable | Tipo | Valores ausentes |
| --- | --- | --- |
| `projectID` | `int64` | 0 |
| `acronym` | `str` | 0 |
| `title` | `str` | 0 |
| `summary` | `str` | 0 |
| `startDate` | `datetime64[us]` | 11 |
| `endDate` | `datetime64[us]` | 11 |
| `totalCost` | `float64` | 0 |
| `ecMaxContribution` | `float64` | 0 |
| `masterCall` | `str` | 20358 |
| `subCall` | `str` | 0 |
| `fundingScheme` | `str` | 0 |
| `rcn` | `int64` | 0 |
| `topic` | `str` | 0 |
| `topic_title` | `str` | 0 |
| `countryContr` | `str` | 0 |
| `coordinatorCountry` | `str` | 0 |
| `euroSciVocCode` | `str` | 3326 |
| `publicationID` | `str` | 18166 |
| `patentID` | `str` | 34499 |

Cuando falta una fecha, la duración del proyecto queda como dato ausente. En la extensión, ese valor se imputa con la mediana de entrenamiento.

## Protocolo experimental

Semilla 42. Partición por grupos de resumen normalizado: **22389 entrenamiento**, **4795 validación**, **4798 test**, aproximadamente 70/15/15. Los 24 registros adicionales con texto repetido se mantienen en el mismo grupo; 3 grupos tienen etiquetas diferentes. Se estratifica por la primera etiqueta del grupo. [Distribución por partición](results/class_distribution.csv).

Vocabulario, IDF, Word2Vec, SVD, imputación y escalado se ajustan solo con entrenamiento. Se eligen C, ponderación de clases, dropout, learning rate y época por macro-F1 de validación. Se conserva el modelo que mejor rindió en validación. El test se abre una vez fijadas todas las configuraciones. El [plan de evaluación](results/evaluation_plan.json) registra las huellas de los datos y de los modelos seleccionados.

## Representaciones y modelos

Las representaciones convierten cada resumen en un vector numérico. Con esos vectores entrenamos dos clasificadores, una SVM lineal y una red neuronal (MLP). Como referencia (*baseline*), usamos una regla que siempre predice la categoría más frecuente en entrenamiento.

**TF-IDF.** Da más peso a los términos frecuentes en un resumen y poco comunes en el conjunto de entrenamiento. Pasamos a minúsculas, conservamos tokens alfabéticos de más de dos letras, filtramos las *stopwords* inglesas de Scikit-learn y aplicamos *stemming* Snowball. Usamos términos de una y dos palabras, `min_df=3`, `max_df=0.8`, máximo 30.000 características, TF sublineal y normalización L2. El resultado es una matriz dispersa.

**Word2Vec.** Aprende un vector para cada palabra según las palabras que suelen aparecer cerca. Entrenamos *skip-gram* con 200 dimensiones, ventana de 5, mínimo 3 apariciones y 10 épocas. Usamos una hebra y un hash estable para facilitar la reproducción. El vector del documento es la media de los vectores de sus palabras conocidas. Si ninguna está en el vocabulario, se usa un vector de ceros. El escalado se ajusta con entrenamiento.

**BERT congelado.** Usamos `google/bert_uncased_L-2_H-128_A-2` sobre el resumen original con sus pesos fijos. BERT genera un vector por token que depende de su contexto en el texto. Promediamos los vectores de los tokens del texto y excluimos los tokens de relleno y los especiales. La entrada conserva hasta 512 tokens. Usamos un modelo compacto para poder ejecutarlo en CPU.

**SVM lineal.** Aplicamos el mismo algoritmo a las tres representaciones. Probamos C en {0.1, 1, 3} y pesos {sin ponderar, balanced}.

**MLP propia.** Capa oculta de 128 unidades, ReLU, dropout {0.2, 0.4}, AdamW, tasa de aprendizaje 0.001, máximo 25 épocas y paciencia 4. Usamos entropía cruzada con pesos inversamente proporcionales a la raíz cuadrada de la frecuencia de clase. Para TF-IDF aplicamos SVD de 128 componentes ajustada en entrenamiento, seguida de escalado. Esta reducción afecta a la comparación con SVM, que recibe la matriz dispersa completa.

**BERT ajustado (*fine-tuning*).** Añadimos una capa de clasificación al BERT preentrenado y entrenamos ambos con las etiquetas del proyecto. Por presupuesto de CPU, la entrada se limita a 128 tokens. Usamos AdamW, tasas de aprendizaje constantes {1e-4, 3e-4}, batch 32, máximo 2 épocas por candidato, paciencia 2, entropía cruzada sin ponderar las clases y gradientes recortados a norma 1. Conservamos el modelo y la época con mejor validación. Para nivel 1 reutilizamos la tasa de aprendizaje de nivel 2 y volvemos a entrenar con seis clases.

### Cobertura de vocabulario y longitud de entrada

| Partición | Tokens fuera de vocabulario (Word2Vec) | Resúmenes sin tokens utilizables (Word2Vec) | Resúmenes truncados (BERT congelado) | Resúmenes truncados (BERT ajustado) |
| --- | --- | --- | --- | --- |
| Entrenamiento | 1.27 % | 0 | 0.08 % | 99.20 % |
| Validación | 2.62 % | 0 | 0.08 % | 99.10 % |
| Test | 2.54 % | 1 | 0.13 % | 98.87 % |

Los porcentajes de Word2Vec se calculan sobre los tokens que quedan tras el preprocesamiento. El truncamiento de BERT se mide sobre los resúmenes de cada partición.

## Resultados y discusión

Los 22 experimentos (incluidos ambos niveles y la extensión) se han ejecutado con todo el conjunto preparado. Las configuraciones están fijadas por validación; las tablas siguientes muestran la evaluación de test. La ejecución utiliza CPU y el BERT compacto descrito arriba.

La [tabla de candidatos](results/validation_candidates.csv) reúne las búsquedas de SVM y extensión y las épocas de MLP y BERT. En nivel 1, SVM conserva C y pesos de nivel 2, MLP conserva dropout y BERT conserva la tasa de aprendizaje. MLP y BERT vuelven a elegir la época en validación con las nuevas etiquetas.

### Nivel 2

| Modelo | Macro-F1 validación | Accuracy test | Macro-F1 test | F1 ponderado test | IC 95 % macro-F1 |
| --- | --- | --- | --- | --- | --- |
| l2_svm_tfidf | 0.4017 | 0.5119 | 0.4024 | 0.5134 | [0.3710, 0.4258] |
| l2_mlp_word2vec | 0.3436 | 0.4537 | 0.3466 | 0.4582 | [0.3239, 0.3647] |
| l2_mlp_tfidf | 0.3430 | 0.4535 | 0.3271 | 0.4588 | [0.3080, 0.3438] |
| l2_extension_text | 0.3416 | 0.5175 | 0.3453 | 0.5064 | [0.3242, 0.3624] |
| l2_extension_combined | 0.3389 | 0.5179 | 0.3464 | 0.5069 | [0.3258, 0.3639] |
| l2_svm_word2vec | 0.3106 | 0.4639 | 0.3093 | 0.4536 | [0.2874, 0.3276] |
| l2_mlp_contextual | 0.2873 | 0.4056 | 0.2820 | 0.4083 | [0.2663, 0.2956] |
| l2_svm_contextual | 0.2350 | 0.3241 | 0.2339 | 0.3467 | [0.2214, 0.2448] |
| l2_finetune | 0.2222 | 0.4460 | 0.2262 | 0.4222 | [0.2157, 0.2363] |
| l2_extension_metadata | 0.0259 | 0.1440 | 0.0260 | 0.0813 | [0.0234, 0.0284] |
| l2_baseline | 0.0050 | 0.1084 | 0.0050 | 0.0212 | [0.0046, 0.0054] |

![Comparación nivel 2](results/figures/comparison_l2.png)

Entre las tres configuraciones con BERT, el ajustado obtiene la mayor exactitud (44.60 %) y el macro-F1 más bajo (0.2262). Su F1 es cero en 16 de las 39 categorías. Tampoco acertó ningún proyecto de las diez categorías con menos ejemplos de entrenamiento. En el macro-F1, cada una de esas clases pesa lo mismo que una clase frecuente. [Desglose de BERT ajustado](results/per_class/l2_finetune.csv).

El entrenamiento con entropía cruzada sin ponderar da el mismo peso a cada ejemplo, por lo que las categorías frecuentes aportan más ejemplos a la pérdida. Eso puede influir en el patrón observado. El límite de tokens y el presupuesto de épocas también condicionan el resultado. Para medir el efecto de cada decisión por separado haría falta variar una a la vez con los demás ajustes fijos.

La configuración elegida por validación es **l2_svm_tfidf**. De sus 2342 errores, 1158 (49.44 %) predicen otra categoría que también figuraba entre las etiquetas del proyecto. Esto muestra cómo influye en la evaluación la decisión de conservar una única etiqueta. [Análisis de errores](results/error_analysis.json).

![Confusión nivel 2](results/figures/confusion_l2.png)

[Desglose por clase del modelo seleccionado](results/per_class/l2_svm_tfidf.csv).

El 34.50 % de los errores enfrenta categorías de nivel 2 con la misma raíz. El resto cruza ramas de primer nivel.

Las dos categorías más frecuentes en test y las dos con menos ejemplos ilustran por qué el soporte importa al interpretar F1 por clase. En una categoría rara, una sola predicción puede cambiar mucho el resultado.

| Categoría | Casos en test | Precisión | Recall | F1 |
| --- | --- | --- | --- | --- |
| biological sciences | 520 | 0.636 | 0.531 | 0.579 |
| computer and information sciences | 438 | 0.562 | 0.447 | 0.498 |
| other medical sciences | 1 | 0.000 | 0.000 | 0.000 |
| environmental biotechnology | 4 | 0.000 | 0.000 | 0.000 |

Confusiones más frecuentes (conteos, por tanto influidos por el tamaño de las clases):

| Clase real | Predicción | Errores |
| --- | --- | --- |
| biological sciences | basic medicine | 47 |
| basic medicine | clinical medicine | 37 |
| electrical engineering, electronic engineering, information engineering | computer and information sciences | 27 |
| basic medicine | biological sciences | 24 |
| computer and information sciences | electrical engineering, electronic engineering, information engineering | 24 |
| biological sciences | clinical medicine | 22 |
| chemical sciences | biological sciences | 21 |
| biological sciences | chemical sciences | 21 |

### Nivel 1

| Modelo | Macro-F1 validación | Accuracy test | Macro-F1 test | F1 ponderado test | IC 95 % macro-F1 |
| --- | --- | --- | --- | --- | --- |
| l1_svm_tfidf | 0.6371 | 0.6705 | 0.6153 | 0.6711 | [0.5942, 0.6343] |
| l1_extension_text | 0.6219 | 0.6780 | 0.5978 | 0.6745 | [0.5768, 0.6171] |
| l1_extension_combined | 0.6179 | 0.6790 | 0.5940 | 0.6751 | [0.5721, 0.6140] |
| l1_mlp_word2vec | 0.6149 | 0.6430 | 0.5979 | 0.6460 | [0.5792, 0.6162] |
| l1_mlp_tfidf | 0.6037 | 0.6440 | 0.5907 | 0.6468 | [0.5724, 0.6092] |
| l1_finetune | 0.5922 | 0.6501 | 0.6037 | 0.6488 | [0.5825, 0.6239] |
| l1_mlp_contextual | 0.5695 | 0.6175 | 0.5706 | 0.6198 | [0.5519, 0.5886] |
| l1_svm_word2vec | 0.5619 | 0.6409 | 0.5658 | 0.6362 | [0.5449, 0.5870] |
| l1_svm_contextual | 0.5400 | 0.5859 | 0.5413 | 0.5931 | [0.5240, 0.5573] |
| l1_extension_metadata | 0.1594 | 0.3989 | 0.1533 | 0.2907 | [0.1456, 0.1608] |
| l1_baseline | 0.0938 | 0.3916 | 0.0938 | 0.2204 | [0.0913, 0.0962] |

![Comparación nivel 1](results/figures/comparison_l1.png)

La configuración elegida por validación es **l1_svm_tfidf**. De sus 1581 errores, el 58.76 % coincide con un área de nivel 1 que figuraba como alternativa entre las etiquetas del proyecto. [Análisis de errores](results/error_analysis.json).

![Confusión nivel 1](results/figures/confusion_l1.png)

[Desglose por clase del modelo seleccionado](results/per_class/l1_svm_tfidf.csv).

Confusiones más frecuentes (conteos, por tanto influidos por el tamaño de las clases):

| Clase real | Predicción | Errores |
| --- | --- | --- |
| natural sciences | engineering and technology | 221 |
| natural sciences | medical and health sciences | 182 |
| engineering and technology | natural sciences | 173 |
| natural sciences | social sciences | 145 |
| social sciences | natural sciences | 137 |
| social sciences | engineering and technology | 129 |
| medical and health sciences | natural sciences | 93 |
| engineering and technology | social sciences | 90 |

### Incertidumbre y granularidad

Intervalos percentiles bootstrap al 95 % con 2000 remuestreos por grupo de texto. Las diferencias se comparan con remuestreo **pareado**: se usa la misma muestra para cada par. No existe un umbral universal de puntos de F1: para cada par se informa el intervalo de su diferencia. Solo hay evidencia de diferencia con este criterio cuando el intervalo excluye cero. Los intervalos condicionan el análisis al entrenamiento fijo y no corrigen las múltiples comparaciones exploratorias.

Cada remuestra mantiene el conjunto fijo de clases. Una clase muy escasa puede quedar ausente al remuestrear, de modo que conviene leer los intervalos junto al soporte. Por ejemplo, `other medical sciences` cuenta con un solo caso en test en el conjunto suministrado. Véase el desglose por clase.

[Todas las diferencias pareadas](results/paired_comparisons.csv) y [métricas completas](results/metrics.csv).

Nivel 2: las 10 comparaciones del modelo seleccionado tienen intervalos de diferencia que excluyen cero. Existe evidencia de diferencia con el criterio pareado, condicionada al entrenamiento y sin corregir multiplicidad.

Nivel 1: el intervalo incluye cero al comparar el modelo seleccionado con **l1_finetune**. No se afirma una mejora demostrada frente a esas configuraciones. Las otras 9 diferencias excluyen cero según el criterio pareado, con las limitaciones anteriores.

Orden por macro-F1 con SVM. En nivel 2, **tfidf > word2vec > contextual**. En nivel 1, **tfidf > word2vec > contextual**. Los intervalos de las diferencias indican qué posiciones pueden distinguirse con este test.

Orden por macro-F1 con MLP. En nivel 2, **word2vec > tfidf > contextual**. En nivel 1, **word2vec > tfidf > contextual**. Los intervalos de las diferencias indican qué posiciones pueden distinguirse con este test.

| Nivel | Comparación | Δ macro-F1 | IC 95 % |
| --- | --- | --- | --- |
| 2 | SVM: TF-IDF − Word2Vec | +0.0931 | [0.0664, 0.1154] |
| 2 | MLP: Word2Vec − TF-IDF | +0.0195 | [0.0039, 0.0347] |
| 2 | SVM con TF-IDF − BERT ajustado | +0.1762 | [0.1438, 0.2017] |
| 1 | SVM: TF-IDF − Word2Vec | +0.0495 | [0.0276, 0.0719] |
| 1 | MLP: Word2Vec − TF-IDF | +0.0071 | [-0.0080, 0.0218] |
| 1 | SVM con TF-IDF − BERT ajustado | +0.0116 | [-0.0086, 0.0330] |

Con la MLP, el orden observado de Word2Vec y TF-IDF se mantiene en ambos niveles. En el nivel 1, su diferencia queda dentro de la incertidumbre. También en ese nivel, el intervalo de SVM con TF-IDF frente a BERT ajustado incluye cero.

La MLP con TF-IDF recibe una proyección a 128 componentes ajustada sin etiquetas. Al comprimir el texto pueden perder peso términos útiles para distinguir algunos temas. La SVM lineal aprovecha directamente los n-gramas de la matriz dispersa. Para atribuir una parte de la diferencia con Word2Vec a la reducción haría falta medir la misma MLP con TF-IDF a distintas dimensiones.

Por ejemplo, al comparar SVM con TF-IDF y BERT ajustado en nivel 1, la ventaja observada de SVM es de 0.0116 y el extremo inferior del intervalo es −0.0086. Con ese margen inferior de 0.0202, la ventaja observada tendría que superar 0.0202 para que todo el intervalo favoreciera a SVM. Cada par tiene su propio margen de incertidumbre.

Las curvas siguientes muestran la pérdida de entrenamiento y el macro-F1 de validación por época en las redes de nivel 2. El macro-F1 de validación se usó para elegir la época de cada modelo.

![Curvas de entrenamiento y validación](results/figures/learning_curves.png)

## Extensión

¿Cuánto podemos predecir a partir de la ficha administrativa del proyecto? Entrenamos tres regresiones logísticas con las mismas particiones y búsqueda de C. Una recibe solo el resumen representado con TF-IDF, otra solo los metadatos y la tercera recibe ambas entradas.

Los metadatos son log(1+coste), log(1+contribución UE), duración en días, número de países distintos y país coordinador. Para contar países se leen los códigos de `countryContr`, se separan los códigos unidos por punto y coma y se eliminan repeticiones. La mediana, los indicadores de ausencia, StandardScaler y la codificación one-hot se ajustan solo con entrenamiento. Se excluyen `topic`, `topic_title`, códigos temáticos, publicaciones y patentes. La ponderación de los metadatos en la combinación se elige entre {0.3, 1, 3} por validación.

| Nivel | Entrada | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 2 | Solo resumen | 0.5175 | 0.3453 |
| 2 | Solo metadatos | 0.1440 | 0.0260 |
| 2 | Resumen + metadatos | 0.5179 | 0.3464 |
| 1 | Solo resumen | 0.6780 | 0.5978 |
| 1 | Solo metadatos | 0.3989 | 0.1533 |
| 1 | Resumen + metadatos | 0.6790 | 0.5940 |

En nivel 2, la regresión logística con ambas entradas alcanza un 51.79 % de aciertos y 0.3464 de macro-F1. En SVM con TF-IDF esas cifras son 51.19 % y 0.4024. La comparación entre ambos cambia el algoritmo y la ponderación de las clases, entre otros ajustes. Dentro de la extensión, los tres experimentos usan regresión logística sin ponderar las clases y las mismas particiones, de modo que podemos comparar lo que aporta cada entrada bajo ese protocolo.

Para medir qué aporta añadir la ficha al resumen, calculamos la diferencia de macro-F1 entre usar ambas entradas y usar solo el resumen.

| Nivel | Cambio al añadir metadatos | IC 95 % de la diferencia |
| --- | --- | --- |
| 2 | +0.0011 | [-0.0092, 0.0115] |
| 1 | −0.0038 | [-0.0144, 0.0070] |

La ficha por sí sola alcanza un macro-F1 mucho menor que el resumen. Al añadirla, el nivel 2 sube ligeramente y el nivel 1 baja ligeramente. Como ambos intervalos incluyen cero, esas variaciones son compatibles con una diferencia nula. [Comparaciones pareadas](results/paired_comparisons.csv).

## Conclusiones

- **¿Qué modelo elegiríamos?** La validación seleccionó TF-IDF con SVM lineal en los dos niveles. Al distinguir las 39 subáreas, acertó 2456 de 4798 proyectos (51.19 %), con un macro-F1 de 0.4024. Al distinguir las seis áreas generales, acertó 3217 de 4798 (67.05 %), con un macro-F1 de 0.6153. [Tablas de resultados](#resultados-y-discusión).
- **¿Qué cambia al pasar a seis áreas?** El orden observado de las representaciones se mantiene dentro de cada clasificador. TF-IDF queda primero con SVM y Word2Vec con la MLP. En nivel 1, la ventaja de Word2Vec sobre TF-IDF con la MLP queda dentro de la incertidumbre. La SVM con TF-IDF superó al BERT ajustado en nivel 2. En nivel 1, la diferencia se acorta y su intervalo incluye cero. [Comparación por nivel](#incertidumbre-y-granularidad).
- **¿Qué nos dicen los errores?** En nivel 2, el 34.50 % de los fallos de la SVM con TF-IDF ocurre entre subáreas de la misma rama. El resto cruza ramas. En el 49.44 % de sus fallos, el modelo predijo una etiqueta alternativa que también estaba anotada. Con una única etiqueta por proyecto, el modelo se evalúa por su coincidencia con la categoría elegida, incluso cuando el proyecto tiene varios temas. [Análisis de errores](results/error_analysis.json).
- **¿Qué aporta la ficha?** En la extensión, el resumen aporta la mayor parte de la capacidad predictiva. Añadir coste, duración, financiación y países cambia poco el macro-F1, y en los dos niveles el intervalo incluye cero. Con las variables estudiadas y este clasificador, la mejora queda sin demostrar. [Resultados de la extensión](#extensión).

## Limitaciones

- **Etiquetas.** Una sola categoría simplifica proyectos que tratan varios temas. Además, el proceso de anotación es parcialmente automático y cuenta con revisión experta. Parte de la correspondencia de las etiquetas con el texto podría proceder de ese proceso.
- **Clases pequeñas y tamaño del test.** En algunas clases hay muy pocos casos y un acierto puede cambiar mucho su F1. Los intervalos estiman la incertidumbre del test para los modelos ya entrenados. Para estimar cuánto varían los resultados entre entrenamientos haría falta repetir con varias semillas. La partición agrupa duplicados exactos tras normalizar el texto y podrían quedar resúmenes muy parecidos en grupos distintos.
- **Configuraciones de los modelos.** El BERT ajustado recortó el 98.87 % de los resúmenes de test con el límite de 128 tokens y se entrenó como máximo dos épocas por candidato. También dio el mismo peso a cada proyecto durante el entrenamiento, con más ejemplos de las clases frecuentes. Estas decisiones pueden haber influido en el resultado. En TF-IDF, la reducción dimensional de la MLP también condiciona la comparación con la SVM.
- **Alcance de la extensión.** Estimamos la utilidad de cinco variables administrativas para predecir temas con regresión logística. El experimento mide su capacidad predictiva y deja abierta su utilidad con otras variables o configuraciones.

## Trabajo futuro

- **Medir cuánto aporta ajustar BERT.** Comparar dos versiones del mismo BERT con el mismo límite de tokens, los mismos datos de entrenamiento y la misma capa de clasificación. En una versión se mantendrían fijos los pesos de BERT y en la otra se actualizarían. Evaluar ambas en una nueva muestra de prueba ayudaría a medir el efecto del ajuste cuando las dos versiones leen la misma cantidad de texto.
- **Predecir varios temas por proyecto.** Entrenar un clasificador multietiqueta con todas las categorías válidas de cada proyecto. Así podríamos medir qué proporción de las categorías anotadas recupera el modelo y qué proporción de sus predicciones coincide con esas anotaciones.

## Reproducción

El lanzador `run.py` ejecuta la preparación de datos, el entrenamiento y la evaluación. El código de cada etapa está en `src/cordis/`. Se necesita Python 3.12, las versiones de `requirements-lock.txt` y los dos Excel del curso en `data/raw/`. [Guía de instalación y ejecución](docs/USO.md).

Una vez preparado el entorno, este comando ejecuta los 22 experimentos desde PowerShell.

```powershell
.\.venv\Scripts\python.exe run.py --config configs/reproduce.json all
```

La ejecución guarda su informe en `results/reproduction/INFORME.md`. Las tablas y figuras de esta entrega se pueden consultar directamente en [results](results/).

## Fuentes y herramientas

Usamos el enunciado `Proyecto_Final_CORDIS_ES_v2.pdf` y los Excel del ZIP H2020 facilitados en la asignatura. Contamos con el apoyo de Codex para estructurar el proyecto, programar, preparar la documentación y revisar resultados. Las tablas y gráficas proceden de las ejecuciones del proyecto. Recogemos las referencias de modelos, bibliotecas y material de apoyo en [FUENTES](docs/FUENTES.md).
