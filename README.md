# Clasificación temática de proyectos H2020 con CORDIS

Proyecto final de Tratamiento de Datos.

A partir del resumen en inglés de cada proyecto H2020, queremos predecir su disciplina científica en EuroSciVoc. Para ello probamos varias formas de representar el texto y de clasificarlo. En la extensión medimos cuánto aportan los datos de la ficha, como el coste y la duración.

[Resultados](#resultados-y-discusión) · [Extensión](#extensión) · [Conclusiones](#conclusiones) · [Cómo reproducirlo](#reproducción)

## Problema y etiquetas

EuroSciVoc organiza las disciplinas en áreas generales (nivel 1) y subáreas (nivel 2). Para asignar una única subárea a cada proyecto, recorremos su lista de códigos y tomamos el primero que permite obtener una categoría válida de nivel 2. Guardamos también las categorías alternativas y el área general del código elegido para analizar errores y repetir la clasificación en nivel 1.

El Excel original tiene 35.378 proyectos y 19 variables. Conservamos **31.982 proyectos** (90,4008 %), repartidos en **39 subáreas** de nivel 2 y **6 áreas** de nivel 1. Descartamos 3.396 proyectos porque no tenían una etiqueta válida. Todos tenían resumen. [Resumen de la preparación de datos](results/data_audit.json).

El 90,31 % que indica el enunciado sale si miramos solo el primer código de cada proyecto. Con esa regla quedan 31.951 proyectos (90,3132 %). Al buscar el primer código que permite obtener una subárea, como pide el enunciado, recuperamos 31 proyectos más. El Excel de EuroSciVoc tiene 1.013 filas y tres de ellas carecen de código.

Solo el 32,23 % de los proyectos que usamos está anotado en una única subárea. En el nivel de áreas generales esa proporción sube al 47,23 %. Por eso, al revisar los fallos, comprobamos qué otras etiquetas tenía cada proyecto.

## Exploración

La clase mayoritaria es **biological sciences**, con el 10.83 % del conjunto. La relación entre la mayor y la menor clase es 384.9:1. La menor tiene 9 proyectos.

![Distribución de categorías](results/figures/classes_l2.png)

La **exactitud** (*accuracy*) es la proporción de proyectos que el modelo clasifica correctamente. El **F1** de cada categoría combina la proporción de sus predicciones que son correctas (*precision*) y la proporción de sus casos reales que se detectan (*recall*). El **macro-F1** es la media de esos F1 y da el mismo peso a cada categoría. Lo usamos como métrica principal porque también refleja el rendimiento en las categorías poco frecuentes.

La mediana de longitud de los resúmenes es de 276 palabras y el percentil 95 es de 307. Solo usamos los resúmenes de entrenamiento para contar los términos frecuentes y escoger los ejemplos.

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

Cuando falta una fecha, tratamos la duración del proyecto como un dato ausente. En la extensión usamos la mediana de las duraciones de entrenamiento para rellenarlo.

## Protocolo experimental

Usamos la semilla 42 para repartir los proyectos entre **entrenamiento (22.389)**, **validación (4.795)** y **prueba (4.798)**, aproximadamente en proporción 70/15/15. Si dos proyectos tienen el mismo resumen tras normalizar el texto, van a la misma partición. Hay 24 filas adicionales con un resumen repetido y en tres grupos las etiquetas difieren. Para mantener proporciones de clases parecidas, repartimos los grupos según la primera etiqueta de cada uno. [Distribución por partición](results/class_distribution.csv).

Ajustamos el vocabulario, el IDF, Word2Vec, la SVD, la imputación y el escalado solo con los datos de entrenamiento. Elegimos los ajustes de cada modelo según su macro-F1 en validación, incluida la época en los modelos neuronales. Usamos el conjunto de prueba cuando ya habíamos fijado las configuraciones. El plan guarda las huellas digitales de los datos y de los modelos elegidos. [Plan de evaluación](results/evaluation_plan.json).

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

En Word2Vec contamos los tokens que quedan fuera del vocabulario después de preprocesar el texto. En BERT contamos qué proporción de resúmenes tuvimos que recortar en cada partición.

## Resultados y discusión

Ejecutamos los 22 experimentos en CPU con todo el conjunto preparado. La cifra incluye los dos niveles y la extensión. Las tablas recogen el macro-F1 de validación y las métricas de los modelos en el conjunto de prueba.

Al pasar a seis áreas, reutilizamos C y los pesos de clase de la SVM, el dropout de la MLP y la tasa de aprendizaje de BERT. Volvimos a escoger la época de la MLP y de BERT en validación con las nuevas etiquetas. [Ajustes probados durante la validación](results/validation_candidates.csv).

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

Durante el ajuste de BERT, todos los resúmenes pesan lo mismo en la función de pérdida. Las categorías frecuentes tienen más ejemplos y eso puede influir en los fallos de las categorías pequeñas. El recorte del texto y el límite de dos épocas también pueden influir. Para saber cuánto pesa cada decisión tendríamos que probar los cambios de uno en uno.

En validación elegimos TF-IDF con SVM lineal (`l2_svm_tfidf`). En el conjunto de prueba falló en 2.342 proyectos. En 1.158 de esos fallos (49,44 %), la categoría predicha también estaba anotada para el proyecto. [Análisis de errores](results/error_analysis.json).

![Confusión nivel 2](results/figures/confusion_l2.png)

[Desglose por clase del modelo seleccionado](results/per_class/l2_svm_tfidf.csv).

En el 34,50 % de esos errores, las dos subáreas pertenecían a la misma área general. En los demás casos, la subárea predicha pertenecía a otra rama.

La tabla muestra las dos categorías con más proyectos en prueba y las dos con menos. Cuando hay pocos casos, acertar un proyecto más puede cambiar mucho el F1 de esa categoría.

| Categoría | Casos en test | Precisión | Recall | F1 |
| --- | --- | --- | --- | --- |
| biological sciences | 520 | 0.636 | 0.531 | 0.579 |
| computer and information sciences | 438 | 0.562 | 0.447 | 0.498 |
| other medical sciences | 1 | 0.000 | 0.000 | 0.000 |
| environmental biotechnology | 4 | 0.000 | 0.000 | 0.000 |

La tabla recoge las confusiones más frecuentes en número de proyectos. Las categorías grandes tienen más casos en los que pueden aparecer errores.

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

En nivel 1 también elegimos TF-IDF con SVM lineal (`l1_svm_tfidf`). En prueba falló en 1.581 proyectos. En el 58,76 % de esos fallos, predijo un área que también estaba anotada para ese proyecto. [Análisis de errores](results/error_analysis.json).

![Confusión nivel 1](results/figures/confusion_l1.png)

[Desglose por clase del modelo seleccionado](results/per_class/l1_svm_tfidf.csv).

Estas fueron las confusiones más frecuentes entre las seis áreas generales.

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

Para estimar la incertidumbre, construimos 2.000 muestras seleccionando grupos de resúmenes del test con reemplazo. Usamos los percentiles para obtener intervalos *bootstrap* del 95 %. En cada comparación usamos las mismas muestras para ambos modelos. Así obtenemos un intervalo **pareado** para su diferencia de macro-F1. Cuando ese intervalo incluye cero, el test es compatible con que la diferencia sea nula.

Durante el remuestreo usamos los modelos ya entrenados y mantenemos la misma lista de clases. Una muestra puede quedarse sin ejemplos de una clase rara. Por ejemplo, `other medical sciences` tiene un solo proyecto en el test original. Conviene mirar los intervalos junto al número de casos por clase. Los intervalos de cada par se calculan sin una corrección por el número total de comparaciones.

[Todas las diferencias pareadas](results/paired_comparisons.csv) y [métricas completas](results/metrics.csv).

Con 39 subáreas, los intervalos de las diez comparaciones de la SVM con TF-IDF frente a las demás configuraciones favorecen a la SVM. Con seis áreas, esto ocurre en nueve comparaciones. En la comparación restante, frente a BERT ajustado, el intervalo incluye cero.

El orden de las tres representaciones se repite al pasar de 39 subáreas a seis áreas. Con SVM, primero queda TF-IDF, seguido de Word2Vec y BERT congelado. Con la MLP, Word2Vec queda primero, seguido de TF-IDF y BERT congelado. La tabla muestra los intervalos de algunas de esas diferencias.

| Nivel | Comparación | Δ macro-F1 | IC 95 % |
| --- | --- | --- | --- |
| 2 | SVM: TF-IDF − Word2Vec | +0.0931 | [0.0664, 0.1154] |
| 2 | MLP: Word2Vec − TF-IDF | +0.0195 | [0.0039, 0.0347] |
| 2 | SVM con TF-IDF − BERT ajustado | +0.1762 | [0.1438, 0.2017] |
| 1 | SVM: TF-IDF − Word2Vec | +0.0495 | [0.0276, 0.0719] |
| 1 | MLP: Word2Vec − TF-IDF | +0.0071 | [-0.0080, 0.0218] |
| 1 | SVM con TF-IDF − BERT ajustado | +0.0116 | [-0.0086, 0.0330] |

Con la MLP de nivel 1, Word2Vec queda por delante de TF-IDF en la tabla. El intervalo de esa diferencia incluye cero.

La SVM usa el vector de TF-IDF completo. Para la MLP lo reducimos a 128 componentes con SVD, que ajustamos sin usar las etiquetas. Es posible que en esa reducción se pierda parte de la información de algunos términos. Probar otras dimensiones con la misma MLP permitiría comprobar cuánto influye esa decisión.

¿Qué diferencia haría falta para distinguir dos modelos? En nivel 1, la SVM con TF-IDF supera a BERT ajustado por 0,0116, y el intervalo baja hasta −0,0086. Si se mantuviera ese margen inferior de 0,0202, la ventaja tendría que ser mayor que 0,0202 para que todo el intervalo quedara por encima de cero. El margen depende de la pareja de modelos.

Las curvas siguientes muestran la pérdida de entrenamiento y el macro-F1 de validación por época en las redes de nivel 2. El macro-F1 de validación se usó para elegir la época de cada modelo.

![Curvas de entrenamiento y validación](results/figures/learning_curves.png)

## Extensión

¿Cuánto podemos predecir a partir de la ficha administrativa del proyecto? Entrenamos tres regresiones logísticas con las mismas particiones y búsqueda de C. Una recibe solo el resumen representado con TF-IDF, otra solo los metadatos y la tercera recibe ambas entradas.

De la ficha usamos el coste, la contribución de la UE, la duración en días, el país coordinador y el número de países distintos que participan. Aplicamos `log(1 + x)` a las dos cantidades de dinero. Contamos los países a partir de `countryContr`, separando los códigos por punto y coma y quitando los repetidos.

Ajustamos la imputación por mediana, los indicadores de ausencia, el escalado con `StandardScaler` y la codificación *one-hot* solo con entrenamiento. Dejamos fuera `topic`, `topic_title`, los códigos temáticos, las publicaciones y las patentes. En la variante que combina ficha y resumen, elegimos el peso de los metadatos entre {0.3, 1, 3} según la validación.

| Nivel | Entrada | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 2 | Solo resumen | 0.5175 | 0.3453 |
| 2 | Solo metadatos | 0.1440 | 0.0260 |
| 2 | Resumen + metadatos | 0.5179 | 0.3464 |
| 1 | Solo resumen | 0.6780 | 0.5978 |
| 1 | Solo metadatos | 0.3989 | 0.1533 |
| 1 | Resumen + metadatos | 0.6790 | 0.5940 |

En nivel 2, la regresión logística con resumen y ficha logra un 51,79 % de aciertos y un macro-F1 de 0,3464. La SVM con TF-IDF logra un 51,19 % de aciertos y un macro-F1 de 0,4024. Cambian tanto el algoritmo como los ajustes. Para medir lo que aporta cada entrada, comparamos las tres regresiones logísticas con las mismas particiones y sin pesos de clase.

Para medir qué aporta añadir la ficha al resumen, calculamos la diferencia de macro-F1 entre usar ambas entradas y usar solo el resumen.

| Nivel | Cambio al añadir metadatos | IC 95 % de la diferencia |
| --- | --- | --- |
| 2 | +0.0011 | [-0.0092, 0.0115] |
| 1 | −0.0038 | [-0.0144, 0.0070] |

La ficha por sí sola consigue un macro-F1 mucho menor que el resumen. Al añadirla al texto, el macro-F1 sube un poco en nivel 2 y baja un poco en nivel 1. En ambos casos, el intervalo incluye cero y queda sin demostrar una mejora. [Comparaciones pareadas](results/paired_comparisons.csv).

## Conclusiones

- **¿Qué modelo elegiríamos?** Elegimos TF-IDF con SVM lineal en validación en los dos niveles. Al distinguir 39 subáreas, acertó 2.456 de 4.798 proyectos (51,19 %) y obtuvo 0,4024 de macro-F1. Con seis áreas generales acertó 3.217 de 4.798 (67,05 %) y obtuvo 0,6153 de macro-F1. [Tablas de resultados](#resultados-y-discusión).
- **¿Qué cambia al pasar a seis áreas?** El orden de las representaciones se mantiene. TF-IDF queda primero con SVM y Word2Vec con la MLP. Con seis áreas, la ventaja de Word2Vec sobre TF-IDF con la MLP es pequeña y su intervalo incluye cero. La SVM con TF-IDF superó al BERT ajustado al predecir subáreas. Al pasar a seis áreas, esa diferencia se reduce y su intervalo incluye cero. [Comparación por nivel](#incertidumbre-y-granularidad).
- **¿Qué nos dicen los errores?** El 34,50 % de los fallos de la SVM de nivel 2 se produjo entre subáreas de la misma rama. En el 49,44 % de los fallos, la SVM predijo otro tema que ya figuraba entre las etiquetas del proyecto. Esos casos se cuentan como fallos porque evaluamos una única etiqueta por proyecto. [Análisis de errores](results/error_analysis.json).
- **¿Qué aporta la ficha?** En la extensión, el resumen fue lo más informativo. Con esta regresión logística, añadir los datos de la ficha apenas cambió el macro-F1. En los dos niveles, el intervalo de esa diferencia incluye cero. [Resultados de la extensión](#extensión).

## Limitaciones

- **Etiquetas.** Al usar una categoría por proyecto se pierde información sobre los proyectos que tratan varios temas. Como la anotación combina sugerencias automáticas con revisión experta, parte de la relación entre el resumen y su etiqueta puede venir del propio proceso de anotación.
- **Particiones y clases pequeñas.** En las clases con pocos proyectos de prueba, un solo acierto puede cambiar bastante el F1. Los intervalos se calculan con los modelos ya entrenados. Para medir cuánto cambiaría el resultado al entrenar de nuevo, habría que repetir con varias semillas. Al dividir los datos agrupamos los resúmenes idénticos tras normalizarlos, y pueden quedar textos muy parecidos en particiones distintas.
- **Configuraciones de los modelos.** Con el límite de 128 tokens, el BERT ajustado recortó el 98,87 % de los resúmenes de prueba. Entrenamos cada candidato un máximo de dos épocas y dimos el mismo peso a cada ejemplo. Estas decisiones pueden haber influido en el resultado. En la comparación entre SVM y MLP con TF-IDF hay que tener en cuenta que la MLP recibe un vector reducido.
- **Alcance de la extensión.** Los resultados corresponden a las cinco variables que probamos con regresión logística. Queda por ver cómo funcionarían otros datos de la ficha u otros clasificadores.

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
