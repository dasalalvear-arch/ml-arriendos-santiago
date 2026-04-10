# Predictor de Precios de Gasolina 93 en Chile

Modelo de Machine Learning que predice el precio de la Gasolina 93 en estaciones de servicio de Chile, 
utilizando datos reales del sistema Bencina en Línea de la Comisión Nacional de Energía (CNE).

## Resultado
El modelo logra un error promedio de $8 por litro sobre precios reales de 2024.

## Datos
- Fuente: Comisión Nacional de Energía (CNE) — Bencina en Línea
- Período: 2024
- Variables usadas: región, comuna, mes, día

## Tecnologías
- Python
- pandas
- scikit-learn (Random Forest Regressor)
- matplotlib

## Cómo ejecutar

1. Clona el repositorio
2. Instala las dependencias:
   pip install pandas scikit-learn matplotlib
3. Descarga los datos desde energiaabierta.cl y colócalos en la carpeta /data
4. Ejecuta el script:
   python Mltraing.py

## Estructura del proyecto
ml-arriendos-santiago/
│
├── data/
│   └── 2024.csv.bz2
├── Mltraing.py
└── README.md

## Autor
David Alvear — Estudiante de Ingeniería Civil en Computación, UTEM