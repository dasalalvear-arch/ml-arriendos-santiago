import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

#carga de datos del año 2024
df = pd.read_csv("data/2024.csv.bz2", compression="bz2", sep=",", encoding="latin-1", low_memory=False)
#solo gasolina 93
df = df[df["combustible"] == "93"].copy()
#sacar los precios raros(solo precios realistas entre $900 y $2000)
df = df[(df["precio"] >= 900) & (df["precio"] <= 2000)]
#convertir fecha
df["fecha_actualizacion"] = pd.to_datetime(df["fecha_actualizacion"])
df["mes"] = df["fecha_actualizacion"].dt.month
df["dia"] = df["fecha_actualizacion"].dt.day

#limpieza de nulls
df = df.dropna(subset=["precio", "nom_region", "nom_comuna", "mes"])
#categorias a numeros
df["region_cod"] = df["nom_region"].astype("category").cat.codes
df["comuna_cod"] = df["nom_comuna"].astype("category").cat.codes

#preparacion de x e y
X = df[["region_cod", "comuna_cod", "mes", "dia"]]
y = df["precio"]

#dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#entrenar el modelo
modelo = RandomForestRegressor(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)
#evaluando el modelo
predicciones = modelo.predict(X_test)
mae = mean_absolute_error(y_test, predicciones)
print(f"Error promedio del modelo: ${mae:.0f} por litro")

#graficos
plt.figure(figsize=(10, 5))
plt.scatter(y_test[:300], predicciones[:300], alpha=0.5)
plt.plot([900, 2000], [900, 2000], color="red", linestyle="-", label="Predicción perfecta")
plt.xlabel("Precio real")
plt.ylabel("Precio prediccion (y tongo)")
plt.title("Real vs Prediccion — Gasolina 93 Chile 2024")
plt.legend()
plt.tight_layout()
plt.show()