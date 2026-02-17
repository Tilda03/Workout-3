"""
WORKOUT 3 – Ordinära differentialekvationer
Uppgift 1–5
"""

import numpy as np

# ============================================================
# Uppgift 1 – Heuns metod
# ============================================================
"""
Vi ska utföra ett steg med Heuns metod för ODE:n

    y'(t) = y(t) + t,    y(0) = 0

Heuns metod är en explicit enstegsmetod:
    k1 = h f(t_n, y_n)
    k2 = h f(t_n + h, y_n + k1)
    y_{n+1} = y_n + 0.5 (k1 + k2)
"""

def f1(t, y):
    return y + t

def heun_step(f, t, y, h):
    k1 = h * f(t, y)
    k2 = h * f(t + h, y + k1)
    return y + 0.5 * (k1 + k2)

t0 = 0.0
y0 = 0.0
h = 0.1

y1 = heun_step(f1, t0, y0, h)

print("Uppgift 1:")
print(f"y1 = {y1:.1}",)
print()


# ============================================================
# Uppgift 2 – Klassificering av metoder
# ============================================================
"""
Uppgift 2 är en ren teoriuppgift och kräver ingen beräkning.

Vi motiverar svaren i kommentarform:

a) y_{i+1} = y_{i-1} + 2h f(t_i, y_i)
   - y_{i+1} beror inte på sig själv → explicit
   - använder y_{i-1} → flerstegsmetod

b) Adams–Bashforth:
   - endast tidigare värden → explicit flerstegsmetod

c) y_{i+1} förekommer på högerledet → implicit
   - endast ett tidigare steg → enstegsmetod

d) Heuns metod:
   - y_{i+1} beror inte på sig själv → explicit
   - enstegsmetod
"""

print("Uppgift 2: Se kommentarer i koden.")
print()


# ============================================================
# Uppgift 3 – Riktningsfält
# ============================================================
"""
Även detta är en teori-/tolkningsuppgift.

Motivering:
- Euler framåt använder lutningen i (t_i, y_i)
- Euler bakåt använder lutningen i (t_{i+1}, y_{i+1})
- Implicit trapets använder medelvärdet av dessa lutningar

Detta ger valen:
a) Euler framåt → punkt f
b) Euler bakåt → punkt d
c) Implicit trapets → punkt e
"""

print("Uppgift 3: Se kommentarer i koden.")
print()


# ============================================================
# Uppgift 4 – Andra ordningens ODE → system
# ============================================================
"""
Vi har ODE:n:
    y''(t) + a y'(t) + b y(t) = g(t)

Vi inför nya variabler:
    z1 = y
    z2 = y'

Då fås systemet:
    z1' = z2
    z2' = -a z2 - b z1 + g(t)
"""

def system(t, z, a, b, g):
    z1, z2 = z
    dz1 = z2
    dz2 = -a*z2 - b*z1 + g(t)
    return np.array([dz1, dz2])

# Begynnelsevärden
z0 = np.array([1.0, 0.0])

print("Uppgift 4:")
print("Systemet är implementerat som en Python-funktion.")
print("Begynnelsevärden:", z0)
print()


# ============================================================
# Uppgift 5 – Euler bakåt + Newton–Raphson
# ============================================================
"""
Differentialekvationen:
    y'(t) + 1000 cos(y(t)) - 100 t = 0

Omskrivet:
    y'(t) = -1000 cos(y) + 100 t

Euler bakåt:
    y_{i+1} = y_i + h f(t_{i+1}, y_{i+1})

Detta ger en icke-linjär ekvation i y_{i+1}, som löses med Newton–Raphson.
"""

def g(x, yi, ti1, h):
    return x + h*(1000*np.cos(x) - 100*ti1) - yi

def g_prime(x, h):
    return 1 - 1000*h*np.sin(x)

def newton(yi, ti1, h, tol=1e-10, max_iter=50):
    x = yi  # startgissning
    for _ in range(max_iter):
        x_new = x - g(x, yi, ti1, h) / g_prime(x, h)
        if abs(x_new - x) < tol:
            return x_new
        x = x_new
    return x

def euler_backward_step(yi, ti, h):
    ti1 = ti + h
    return newton(yi, ti1, h)

# Exempel: ett tidssteg
y0 = -0.5
t0 = 0.0
h = 0.01

y1 = euler_backward_step(y0, t0, h)

print("Uppgift 5:")
print(f"y1 efter ett steg med Euler bakåt = {y1:.3}")
