import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Загрузка эпизода
data = np.load("dataset/demo/episode_0000.npz")

images = data["obs"]
actions = data["actions"]

# Вывод информации о массивах
print("images.shape:", images.shape)
print("actions.shape:", actions.shape)
print("Тип данных изображений:", images.dtype)
print("Успешность эпизода:", data["success"])

# Проверка корректности эпизода
print("Эпизод корректен:",
      data["success"] == 1 and images.ndim == 4)

# Выбор кадров
steps = [0, 10, 20, len(images) - 1]

fig, axes = plt.subplots(1, len(steps), figsize=(16, 5))

# Визуализация кадров и векторов действий
for ax, step in zip(axes, steps):
    ax.imshow(images[step])
    ax.set_title(f"Step {step}")
    ax.set_xticks([])
    ax.set_yticks([])

    action = actions[step]

    print(f"\nШаг {step}:")
    print(np.round(action, 4))

    first = ", ".join(f"{v:.3f}" for v in action[:4])
    second = ", ".join(f"{v:.3f}" for v in action[4:])

    ax.set_xlabel(
        f"[{first},\n{second}]",
        fontsize=10
    )

plt.tight_layout()

# Сохранение изображения
plt.savefig("episode_frames.png", dpi=150)
plt.close()

print("\nИзображение сохранено: episode_frames.png")
