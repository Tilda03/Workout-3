import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =========================
# Problemdefinition
# =========================

A = np.array([
    [0, 1, 0],
    [0, 0, 1],
    [-1, -1, -1]
])

def g(t):
    return np.array([0, 0, np.sin(2*np.pi*t)])

def f(t, z):
    return A @ z + g(t)

z0 = np.array([1, 0, 0])
t_span = (0, 10)

# =========================
# solve_ivp (uppgift 1d)
# =========================

sol = solve_ivp(f, t_span, z0, dense_output=True)

t_ref = np.linspace(0, 10, 2000)
y_ref = sol.sol(t_ref)[0]

# =========================
# RK4 (extra 3a)
# =========================

def rk4(f, t_span, y0, n):
    h = (t_span[1] - t_span[0]) / n
    t = np.linspace(t_span[0], t_span[1], n+1)
    y = np.zeros((len(y0), n+1))
    y[:, 0] = y0

    for i in range(n):
        k1 = f(t[i], y[:, i])
        k2 = f(t[i] + h/2, y[:, i] + h/2 * k1)
        k3 = f(t[i] + h/2, y[:, i] + h/2 * k2)
        k4 = f(t[i] + h, y[:, i] + h * k3)
        y[:, i+1] = y[:, i] + h/6 * (k1 + 2*k2 + 2*k3 + k4)

    return t, y

t_rk4, z_rk4 = rk4(f, t_span, z0, n=200)
y_rk4 = z_rk4[0]

# =========================
# Euler bakåt (extra 3b)
# =========================

def euler_backward(A, g, t_span, y0, n):
    h = (t_span[1] - t_span[0]) / n
    t = np.linspace(t_span[0], t_span[1], n+1)
    y = np.zeros((len(y0), n+1))
    y[:, 0] = y0
    I = np.eye(len(y0))

    for i in range(n):
        rhs = y[:, i] + h * g(t[i+1])
        y[:, i+1] = np.linalg.solve(I - h*A, rhs)

    return t, y

t_eb, z_eb = euler_backward(A, g, t_span, z0, n=2000)
y_eb = z_eb[0]

# =========================
# Plottning och jämförelse
# =========================

plt.figure(figsize=(10,6))
plt.plot(t_ref, y_ref, label="solve_ivp (referens)", linewidth=3)
plt.plot(t_rk4, y_rk4, "--", label="RK4")
plt.plot(t_eb, y_eb, ":", label="Euler bakåt")
plt.xlabel("t")
plt.ylabel("y(t)")
plt.legend()
plt.title("Jämförelse av numeriska metoder")
plt.show()
