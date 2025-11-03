import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# 1. Configuración inicial
# -----------------------------
np.random.seed(42)
n_points = 10
points = np.random.rand(n_points, 2) * 100
base = np.array([[50, 50]])
points = np.vstack([base, points])

# -----------------------------
# 2. Funciones auxiliares
# -----------------------------
def total_distance(route):
    d = 0
    for i in range(len(route) - 1):
        d += np.linalg.norm(points[route[i]] - points[route[i + 1]])
    return d

def decode_route(individual):
    order = np.argsort(individual)
    route = np.concatenate(([0], order + 1, [0]))
    return route

# -----------------------------
# 3. Evolución Diferencial
# -----------------------------
def differential_evolution(pop_size=50, F=0.8, CR=0.9, generations=200):
    dim = n_points
    pop = np.random.rand(pop_size, dim)
    fitness = np.array([total_distance(decode_route(ind)) for ind in pop])
    best_idx = np.argmin(fitness)
    best = pop[best_idx]

    distances = []

    # Guardar rutas decodificadas de toda la población inicial
    initial_routes = [decode_route(ind).astype(int) for ind in pop]

    for g in range(generations):
        for i in range(pop_size):
            idxs = [idx for idx in range(pop_size) if idx != i]
            r1, r2, r3 = pop[np.random.choice(idxs, 3, replace=False)]
            mutant = np.clip(r1 + F * (r2 - r3), 0, 1)
            cross_points = np.random.rand(dim) < CR
            if not np.any(cross_points):
                cross_points[np.random.randint(0, dim)] = True
            trial = np.where(cross_points, mutant, pop[i])
            f = total_distance(decode_route(trial))
            if f < fitness[i]:
                fitness[i] = f
                pop[i] = trial
                if f < fitness[best_idx]:
                    best_idx = i
                    best = trial

        best_route = decode_route(best)
        best_distance = total_distance(best_route)
        distances.append(best_distance)

    best_route = decode_route(best).astype(int)

    # Pesos entre nodos consecutivos
    weights = [np.linalg.norm(points[best_route[i]] - points[best_route[i+1]])
               for i in range(len(best_route)-1)]

    # Salida en consola
    print("===== NODOS DE LA POBLACIÓN INICIAL =====")
    for idx, route in enumerate(initial_routes):
        print(f"Individuo {idx}: {route}")
    print("\n===== RESULTADOS =====")
    print(f"Nodos generados (mejor ruta): {best_route}")
    print("Pesos entre nodos (distancia entre puntos consecutivos):")
    for i, w in enumerate(weights):
        print(f"{best_route[i]} -> {best_route[i+1]} : {w:.2f}")
    print(f"Distancia total de la ruta: {distances[-1]:.2f}")

    return best_route, distances

# -----------------------------
# 4. Ejecutar algoritmo
# -----------------------------
best_route, distances = differential_evolution(generations=150)

# -----------------------------
# 5. Animación con dron y nodos
# -----------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14,6))
plt.tight_layout()

# Gráfico del recorrido del dron
ax1.scatter(points[:,0], points[:,1], c='black', s=50)
ax1.scatter(points[0,0], points[0,1], c='red', s=100, label='Base')
line, = ax1.plot([], [], 'b--o', lw=2)
drone, = ax1.plot([], [], 'ro', markersize=10)
ax1.set_xlim(0, 100)
ax1.set_ylim(0, 100)
ax1.set_title("Recorrido del dron")
ax1.legend()

# Mostrar números de nodo en cada punto
for idx, node in enumerate(best_route):
    ax1.text(points[node,0]+1, points[node,1]+1, str(idx), color='blue', fontsize=10)

# Preparar interpolación de pasos del dron
x_route = points[best_route,0]
y_route = points[best_route,1]
steps_per_segment = 30
x_steps = []
y_steps = []

for i in range(len(best_route)-1):
    x_seg = np.linspace(x_route[i], x_route[i+1], steps_per_segment)
    y_seg = np.linspace(y_route[i], y_route[i+1], steps_per_segment)
    x_steps.extend(x_seg)
    y_steps.extend(y_seg)

# Gráfica de convergencia completa
ax2.plot(range(len(distances)), distances, 'r-')
ax2.set_title("Convergencia del algoritmo")
ax2.set_xlabel("Generaciones")
ax2.set_ylabel("Distancia mínima")
ax2.set_xlim(0, len(distances))
ax2.set_ylim(min(distances)*0.95, max(distances)*1.05)

# Función de animación
def update(frame):
    drone.set_data([x_steps[frame]], [y_steps[frame]])
    line.set_data(x_route, y_route)
    return line, drone

ani = FuncAnimation(fig, update, frames=len(x_steps), interval=100, blit=True)
plt.show()
