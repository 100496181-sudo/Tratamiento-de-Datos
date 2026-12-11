# Cómo ejecutar el proyecto

Usamos Python 3.12. Ejecuta estos comandos en PowerShell desde la carpeta que
contiene `run.py`.

## Instalar las dependencias

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

## Colocar los datos

Crea `data/raw/` y copia dentro `projects.xlsx` y `SciVocCodes.xlsx` de `H2020.zip`,
el fichero facilitado por la asignatura.

## Reproducir los resultados

```powershell
.\.venv\Scripts\python.exe run.py --config configs/reproduce.json all
```

La primera descarga del modelo BERT necesita conexión. `configs/default.json`
define las particiones, la semilla y los ajustes de los modelos.
`configs/reproduce.json` guarda las nuevas salidas en carpetas de reproducción.
Al terminar, el informe se genera en `results/reproduction/INFORME.md`.

Para ver los comandos de cada etapa, ejecuta `python run.py --help` con el entorno
del proyecto. Usa la misma configuración en todas las etapas de una ejecución.

## Ejecutar las pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Las pruebas usan datos de ejemplo y comprueban las etiquetas, las particiones,
las métricas y el entrenamiento de los modelos neuronales.
