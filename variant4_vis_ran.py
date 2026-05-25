import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh

R1 = np.random.randint(0, 10, size=(3, 3)).astype(float)
R2 = np.random.randint(0, 10, size=(3, 3)).astype(float)

A = R1.T @ R1 + np.eye(3)
B = R2.T @ R2 + np.eye(3)

print("Сгенерированная матрица R1:")
print(R1)
print("\nСгенерированная матрица R2:")
print(R2)
print("\nПолученная матрица A = R1^T R1 + I:")
print(A)
print("\nПолученная матрица B = R2^T R2 + I:")
print(B)

lambdas, V = eigh(A, B)

print("\nСобственные значения lambda:")
print(lambdas)

print("\nПроверка V^T B V:")
print(V.T @ B @ V)

print("\nПроверка V^T A V:")
print(V.T @ A @ V)


def ellipsoid(M, n=60):
    """Строит точки эллипсоида x^T M x = 1."""
    eigvals, eigvecs = np.linalg.eigh(M)

    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)

    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    sphere = np.array([x.ravel(), y.ravel(), z.ravel()])

    radii = 1 / np.sqrt(eigvals)
    transform = eigvecs @ np.diag(radii)

    points = transform @ sphere

    X = points[0].reshape(x.shape)
    Y = points[1].reshape(y.shape)
    Z = points[2].reshape(z.shape)

    return X, Y, Z, eigvecs, eigvals


def draw_principal_axes(ax, eigvecs, eigvals, length_scale=1.0, colors=['red', 'green', 'blue']):
    """Рисует главные оси эллипсоида (собственные векторы)."""
    radii = 1 / np.sqrt(eigvals)
    
    for i, (vec, radius) in enumerate(zip(eigvecs.T, radii)):
        direction = vec * radius * length_scale
        ax.plot([-direction[0], direction[0]], 
                [-direction[1], direction[1]], 
                [-direction[2], direction[2]], 
                color=colors[i], linewidth=2.5, alpha=0.9)
        ax.text(direction[0]*1.15, direction[1]*1.15, direction[2]*1.15,
                f'ось {i+1}', color=colors[i], fontsize=9, fontweight='bold')


def setup_ax(ax, title, names=("x1", "x2", "x3")):
    """Оформление одного 3D-графика."""
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    ax.set_zlabel(names[2])

    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.7, 1.7)
    ax.set_zlim(-1.7, 1.7)
    ax.set_box_aspect((1, 1, 1))

    ax.view_init(elev=25, azim=35)
    ax.grid(True, alpha=0.3)


def plot_one(ax, M, title, color, names=("x1", "x2", "x3")):
    """Рисует один эллипсоид с главными осями."""
    X, Y, Z, eigvecs, eigvals = ellipsoid(M)

    ax.plot_surface(X, Y, Z, color=color, alpha=0.35)
    ax.plot_wireframe(X, Y, Z, color="black", alpha=0.2, linewidth=0.4)
    
    draw_principal_axes(ax, eigvecs, eigvals, length_scale=1.0, 
                        colors=['darkred', 'darkgreen', 'darkblue'])
    
    setup_ax(ax, title, names=names)


# Матрицы после диагонализации
B_new = np.eye(3)
A_new = np.diag(lambdas)

# Строим 4 графика
fig = plt.figure(figsize=(12, 10))

ax1 = fig.add_subplot(2, 2, 1, projection="3d")
plot_one(ax1, A, r"До: $x^T A x = 1$", "lightblue", ("x1", "x2", "x3"))

ax2 = fig.add_subplot(2, 2, 2, projection="3d")
plot_one(ax2, B, r"До: $x^T B x = 1$", "orange", ("x1", "x2", "x3"))

ax3 = fig.add_subplot(2, 2, 3, projection="3d")
plot_one(ax3, B_new, r"После: $y^T I y = 1$ (сфера)", "lightgreen", ("y1", "y2", "y3"))

ax4 = fig.add_subplot(2, 2, 4, projection="3d")
plot_one(ax4, A_new, r"После: $y^T \Lambda y = 1$", "lightcoral", ("y1", "y2", "y3"))

plt.suptitle("Визуализация одновременной диагонализации\n(главные оси эллипсоидов)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
