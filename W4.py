import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# Uppgift 1

"""
ODE-problemet:
    y'''(t) = g(t) - y''(t) - y'(t) - y(t) 
    y(0)  = 1
    y'(0) = 0
    y''(0)= 0


a) Omskrivning till första ordningens system

Inför variabler:
    z1 = y
    z2 = y'
    z3 = y''

Derivera:
    z1' = z2
    z2' = z3
    z3' = y'''

Sätt in variablerna:

    z3' = g(t) - z3 - z2 - z1

Systemet blir:
    z3' = g(t) - z3 - z2 - z1
    z1(0) = 1
    z2(0) = 0
    z3(0) = 0
    

Matrisform:

    z'(t) = A z(t) + G(t)

där

    A =
        [0  1  0]
        [0  0  1]
        [-1 -1 -1]

    G(t) = [0, 0, g(t)]


b) Val av metod + stabilitetsanalys

Undersöker stabilitet för homogent system (g(t)=0):

    z'(t) = A z(t)

Egenvärden till A:

    karakteristisk ekvation:
        det(A - λ I) = 0    =>
        | -λ   1   0 |
        |  0  -λ   1 |
        | -1  -1  -1-λ | = 0

Beräkna determinant ger egenvärdena:
    λ1 = -1
    λ2 = i
    λ3 = -i


RK4 stabilitet: steg h måste ligga i stabilitetsområdet.  
- RK4 stabilitet längs imaginära axeln: |h*λ| ≤ 2.82i  
- längs reella axeln: |h*λ| ≤ 2.79  

Eftersom största reella negativ λ = -1:
    h < 2.79

Och största imaginära λ = ±i => h < 2.82 (ok med h < 2.79)


c) Euler bakåt

Euler bakåtformel:
    z_{i+1} = z_i + h f(t_{i+1}, z_{i+1}) = z_i + h (A z_{i+1} + G(t_{i+1}))

Flytta över termer:
    z_{i+1} - h A z_{i+1} = z_i + h G(t_{i+1})
    (I - hA) z_{i+1} = z_i + h G(t_{i+1})

Alltså måste man lösa linjärt system (I - hA) z_{i+1} = högerled varje steg.

"""


A = np.array([[0, 1, 0], [0, 0, 1], [-1, -1, -1]]) # matris A

def g(t):
    return np.sin(2*np.pi*t)


def system(t, z): # systemfunktionen
    G = np.array([0, 0, g(t)])
    return A @ z + G


z0 = np.array([1, 0, 0]) # begynnelsevärden

t_span = (0, 10) # tidsintervall

solution = solve_ivp(system, t_span, z0, dense_output=True) # lös ODE-systemet


t = np.linspace(0, 10, 1000)
z = solution.sol(t)
y = z[0]


# plot
plt.plot(t, y)
plt.xlabel("t")
plt.ylabel("y(t)")
plt.title("Numerisk lösning till ODE-systemet")
plt.show()



# Uppgift 2

"""
Idé:

Felet för en metod av ordning p uppfyller

    fel ≈ C * h^p

Om vi jämför två steg:

    p ≈ log(e1/e2) / log(h1/h2)

Vi använder den minsta steglängden som referens.
"""

h = np.array([0.0001, 0.001, 0.01, 0.02])

y_values = np.array([-0.017384, -0.017386, -0.017610, -0.018343])

# referensvärde
y_ref = y_values[0]

# beräkna fel
errors = np.abs(y_values - y_ref)

print("Uppgift 2:")
print("Steglängder:", h)
print("Fel:", errors)

# uppskatta ordning
e1 = errors[1]
e2 = errors[2]

h1 = h[1]
h2 = h[2]

p = np.log(e1/e2) / np.log(h1/h2)

print("Uppskattad noggrannhetsordning:", p)
print("Metoden verkar ha ungefär ordning 2.")
print()