# Fuentes y reconocimiento

## Material de la asignatura

- `Proyecto_Final_CORDIS_ES_v2.pdf`, fechado 21 de octubre de 2026: definición de
  objetivo, experimentos, control, extensión y entrega. Se siguen sus reglas.
- H2020.zip: `projects.xlsx` y `SciVocCodes.xlsx` facilitados por la asignatura.
- [CORDIS H2020 en el portal europeo](https://data.europa.eu/data/datasets/cordish2020projects):
  procedencia indicada por el enunciado. Los experimentos usan la copia adjunta,
  identificada con SHA-256, no una descarga posterior que pudiera haber cambiado.

## Modelos y metodología

- [BERT Miniatures, Google](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2).
  Modelo usado: BERT-Tiny (L=2, H=128, A=2), licencia Apache 2.0; revisión exacta en
  los manifiestos. Referencia: Turc, Chang, Lee y Toutanova (2019),
  [Well-Read Students Learn Better](https://arxiv.org/abs/1908.08962).
- Mikolov y colaboradores (2013),
  [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781).
- [Documentación oficial de Word2Vec en Gensim](https://radimrehurek.com/gensim/models/word2vec.html).
- [TF-IDF en Scikit-learn](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction).
- [Errores comunes y fuga de información](https://scikit-learn.org/stable/common_pitfalls.html).
- [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html).
- [Clasificación y métricas](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).
- [CrossEntropyLoss, PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
- [Documentación de Transformers](https://huggingface.co/docs/transformers/index).

El [informe del proyecto](../README.md) explica el remuestreo bootstrap pareado
y sus límites. Las versiones de las bibliotecas figuran en `requirements-lock.txt`.

## Herramientas de apoyo

Contamos con el apoyo de Codex para estructurar el proyecto, programar, preparar
la documentación y revisar resultados. Las métricas se calcularon a partir de las
ejecuciones del proyecto.
