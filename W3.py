import numpy as np

# Uppgift 1

def f1(t, y):
    return y + t

def heun(f, t, y, h):
    k1 = h * f(t, y)
    k2 = h * f(t + h, y + k1)
    return y + 0.5 * (k1 + k2)

t0 = 0.0
y0 = 0.0
h = 0.1

y1 = heun(f1, t0, y0, h)

print("Uppgift 1:")
print(f"y1 = {y1:.1}",)
print()


# Uppgift 2

"""
Motivering:

a) y_{i+1} = y_{i-1} + 2h f(t_i, y_i)
   y_{i+1} beror inte på sig själv => explicit
   använder y_{i-1} => flerstegsmetod

b) Adams–Bashforth:
   endast tidigare värden => explicit flerstegsmetod

c) y_{i+1} förekommer på högerledet → implicit
   endast ett tidigare steg => enstegsmetod

d) Heuns metod:
   y_{i+1} beror inte på sig själv => explicit
   enstegsmetod
"""

print("Uppgift 2: Se kommentarer i koden.")
print()


# Uppgift 3

"""

Motivering:

Euler framåt använder lutningen i (t_i, y_i)
Euler bakåt använder lutningen i (t_{i+1}, y_{i+1})
Implicit trapets använder medelvärdet EF och EB

Ger:
a) Euler framåt => punkt f
b) Euler bakåt => punkt d
c) Implicit trapets => punkt e
"""

print("Uppgift 3: Se kommentarer i koden.")
print()


# Uppgift 4

"""
ODE:n:
    y''(t) = g(t) - a * y'(t) - b * y(t)
    y(0) = 1
    y'(0) = 0

Inför nya variabler:
    z1 = y
    z2 = y'

Då fås systemet:
    z1' = z2
    z2' = g(t) -a * z2 - b * z1
    z1(0) = 1
    z2(0) = 0
"""

def system(t, z, a, b, g):
    z1, z2 = z
    dz1 = z2
    dz2 = g(t) -a*z2 - b*z1 
    return np.array([dz1, dz2])

# Begynnelsevärden
z0 = np.array([1.0, 0.0])

print("Uppgift 4:")
print("Systemet är implementerat som en Python-funktion.")
print("Begynnelsevärden:", z0)
print()


# Uppgift 5

"""
Diff.ekv.:
    y'(t) = -1000 cos(y) + 100 t

Euler bakåt:
    y_{i+1} = y_i + h f(t_{i+1}, y_{i+1})

Detta ger en icke-linjär ekvation i y_{i+1}, som löses med Newton–Raphson.
"""

def y(x, yi, ti1, h):
    return x + h*(1000*np.cos(x) - 100*ti1) - yi

def y_prime(x, h):
    return 1 - 1000*h*np.sin(x)

def newton(yi, ti1, h, tol=1e-10, max_iter=50):
    x = yi  # startgissning
    for _ in range(max_iter):
        x_new = x - y(x, yi, ti1, h) / y_prime(x, h)
        if abs(x_new - x) < tol:
            return x_new
        x = x_new
    return x

def euler_backward_step(yi, ti, h):
    ti1 = ti + h
    return newton(yi, ti1, h)


print("Uppgift 5: Se koden.")
