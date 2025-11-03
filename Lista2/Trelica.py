import matplotlib.pyplot as plt
import numpy as np


def greenLagrangeStrain(u, L_0, a, h):
    L = np.sqrt(a**2 + (h + u)**2)
    e_g = (L**2 - L_0**2) / (2 * L_0**2)
    return e_g

def linearStrain(u, L_0, a, h):
    L = np.sqrt(a**2 + (h + u)**2)
    e_l = (L - L_0) / L_0
    return e_l

def solver(a, h, E, A, displacement, steps):
    L_0 = np.sqrt(a**2 + h**2)
    u = np.linspace(0, -displacement, steps)
    e_g = np.zeros(len(u))
    e_l = np.zeros(len(u))
    N_G = np.zeros(len(u))
    N_L = np.zeros(len(u))
    P_G = np.zeros(len(u))
    P_L = np.zeros(len(u))
    
    for i in range(len(u)):
        L = np.sqrt(a**2 + (h + u[i])**2)
        e_g[i] = greenLagrangeStrain(u[i], L_0, a, h)
        e_l[i] = linearStrain(u[i], L_0, a, h)
        N_G[i] = E * A * e_g[i] 
        N_L[i] = E * A * e_l[i]
        P_G[i] = N_G[i] * (h + u[i]) / L
        P_L[i] = N_L[i] * (h + u[i]) / L

    return -u, -P_G, -P_L

def plot_results(u, P_G, P_L, h):
    plt.figure(figsize=(10, 6))
    # plt.scatter(u, P_G, color='red', s=5, label=f'Green-Lagrange h={h} Data Points')
    plt.plot(u, P_G, color='#BA55D3', linestyle='-', linewidth=1, label=f'Deformacao de Green-Lagrange')
    # plt.scatter(u, P_L, color='orange', s=5, label=f'Linear Strain h={h} Data Points')
    plt.plot(u, P_L, color='green', linestyle='-', linewidth=1, label=f'Deformacao Linear')

    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.xlabel("Deslocamento (cm)", fontsize=10)
    plt.ylabel("Forca (N)", fontsize=10)
    plt.title(f"Forca vs Deslocamento - h={h}", fontsize=14)
    plt.legend()
    plt.minorticks_on()
    plt.tick_params(axis='both', which='both', direction='in', top=True, right=True)
    plt.tight_layout()
    plt.show()
# Parameters
a = 10
E = 21000
A = 1.0
steps = 100

# List of h values
h_values = {
    2: 5,
    5: 11,
    9: 20,
    13: 27
}



# Call solver for each h and displacement
for h, displacement in h_values.items():
    u, P_G, P_L = solver(a, h, E, A, displacement, steps)

    # Plot the results
    plot_results(u, P_G, P_L, h)

# exit()
# Read data from the 'results' text file
data = np.loadtxt('resultado.txt')

# Assign the first column to x values and the second column to y values
y_values = data[:, 0]
x_values = data[:, 1]

max=0
index=[]
for i,x in enumerate(x_values):
    if x > max:
        max = x
    else:
        min = x
        index.append(i)
print(index)


x_before = x_values[:index[1]]
x_snap = x_values[index]
x_after = x_values[index[-1]:]

y_before = y_values[:index[1]]
y_snap = y_values[index]
y_after = y_values[index[-1]:]


# new_x_values = np.delete(x_values, index)
# new_y_values = np.delete(y_values, index)
# exit()
# Force= y_values*100
# Displacement= x_values

plt.figure(figsize=(10, 6))
# plt.scatter(u, P_G, color='red', s=5, label=f'Green-Lagrange h={h} Data Points')
plt.plot(x_before, y_before*100, color='#BA55D3', linestyle='-',  label=f'Trecho Inicial')
plt.plot(x_snap, y_snap*100, color='red', linestyle='-', label=f'Instabilidade combinada das duas cupulas')
plt.plot(x_after, y_after*100, color='green', linestyle='-', label=f'Trecho Final')

plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.xlabel("Deslocamento", fontsize=10)
plt.ylabel("Forca", fontsize=10)
plt.title(f"Forca vs Deslocamento", fontsize=14)
plt.legend()
plt.minorticks_on()
plt.tick_params(axis='both', which='both', direction='in', top=True, right=True)
plt.tight_layout()
plt.show()