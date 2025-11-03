import numpy as np
import matplotlib.pyplot as plt
import math

class NonLinearAnalysis:
    def __init__(self, L, S, E_0, SIG_inf, F, tol=1e-3, max_iter=1000):
        # Initialize parameters
        self.L = L
        self.S = S
        self.E_0 = E_0
        self.SIG_inf = SIG_inf
        self.F = F
        self.tol = tol
        self.max_iter = max_iter
        self.error = 1
        # Initialize secant stiffness matrix
        self.Ksec = (E_0 * S / L) * np.array([[1, 0], [0, 1]])
    
    def secant_method(self):
        i = 0
        plot = []
        U = np.linalg.solve(self.Ksec, self.F)
        U0 = U.copy()  # Save initial U for plotting
        
        while self.error > self.tol and i < self.max_iter:
            # Update stiffness matrix Ksec
            delta_U = U[1] - U[0]  # Change in displacement
            if delta_U == 0:  # Prevent division by zero
                delta_U = 1e-9

            self.Ksec = (self.SIG_inf * self.S / delta_U) * (
                1 - math.exp((-self.E_0 * delta_U) / (self.SIG_inf * self.L))
            ) * np.array([[1, 0], [0, 1]])
            
            # Calculate the actual force
            F_a = np.dot(self.Ksec, U)
            
            # Compute the residual R
            R = F_a - self.F
            R[0] = 0  # Enforce boundary condition
            
            # Update error and iteration count
            self.error = np.linalg.norm(R) / np.linalg.norm(self.F)
            i += 1
            plot.append([float(U[1]), float(F_a[1])])

            # Solve for new displacement U using the updated Ksec
            U = np.linalg.solve(self.Ksec, self.F)
            
            # Print iteration information
            print(f"Iteration {i}, Error: {self.error}, Ksec= {self.Ksec}, U= {U}, F_a= {F_a}, R= {R}")
        
        plot = np.array(plot)
        return plot, U, U0
    
    def newton_raphson_method(self):
        i = 0
        plot = []
        U = np.linalg.solve(self.Ksec, self.F)
        F_a = np.dot(self.Ksec, U)
        R = F_a - self.F
        R[0] = 0
        U0 = U.copy()  # Save initial U for plotting
        Ktan = (self.E_0 * self.S / self.L) * math.exp(-self.E_0 * U[1] / (self.SIG_inf * self.L)) * np.array([[1, 0], [0, 1]])
        dU = np.linalg.solve(Ktan, -R)
        
        while self.error > self.tol and i < self.max_iter:
            
            U = U + dU
            
            # Update stiffness matrix Ktan and Ksec
            Ktan = (self.E_0 * self.S / self.L) * math.exp(-self.E_0 * U[1] / (self.SIG_inf * self.L)) * np.array([[1, 0], [0, 1]])
            self.Ksec = (self.SIG_inf * self.S / (U[1] - U[0])) * (
                1 - math.exp((-self.E_0 * (U[1] - U[0])) / (self.SIG_inf * self.L))
            ) * np.array([[1, 0], [0, 1]])
            
            # Calculate the actual force
            F_a = np.dot(self.Ksec, U)
            
            # Compute the residual R
            R = F_a - self.F
            R[0] = 0
            dU = np.linalg.solve(Ktan, -R)
            
            # Update error and iteration count
            self.error = np.linalg.norm(R) / np.linalg.norm(self.F)
            i += 1
            plot.append([float(U[1]), float(F_a[1])])
            
            # Print iteration information
            print(f"Iteration {i}, Error: {self.error}, Ksec= {self.Ksec}, Ktan=,{Ktan} U= {U}, dU={dU} F_a= {F_a}, R= {R}")
        
        plot = np.array(plot)
        return plot, U, U0
    
    @staticmethod
    def plot_results(plot, SIG_inf, E_0, L, S, U0, U, method):
        plt.figure(figsize=(10, 6))
        plt.scatter(plot[:, 0], plot[:, 1], color='red', s=5, label=f'{method} Data Points')
        plt.plot(plot[:, 0], plot[:, 1], color='blue', linestyle='--', linewidth=0.5, label=f'{method} Curve')
        
        x = np.linspace(U0[1], U[1], 100)
        y = (SIG_inf * S) * (1 - np.exp((-E_0 * x) / (SIG_inf * L)))
        plt.plot(x, y, color='green', linewidth=0.5, label='Analytical Solution')
        
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.xlabel("Displacement(m)", fontsize=10)
        plt.ylabel("Force(N)", fontsize=10)
        plt.title(f"Force vs Displacement - {method}", fontsize=14)
        plt.legend()
        plt.minorticks_on()
        plt.tick_params(axis='both', which='both', direction='in', top=True, right=True)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Define parameters
    L, S, E_0, SIG_inf = 1, 0.02, 2 * 10**9, 400 * 10**6
    F = np.array([0, 5_000_000])
    
    # Create analysis object
    analysis = NonLinearAnalysis(L, S, E_0, SIG_inf, F)
    
    # Run the secant method
    method = "Secant Method"
    plot_sec, U_sec, U0_sec = analysis.secant_method()
    analysis.plot_results(plot_sec, SIG_inf, E_0, L, S, U0_sec, U_sec, method)
    
    # Run the Newton-Raphson method
    #== I'm needing to reinitialize the object because the secant method modifies the some of the self. variables, ==#
    #== such as the self.Ksec, and self.error.                                                                     ==#
    
    analysis = NonLinearAnalysis(L, S, E_0, SIG_inf, F)
    method = "Newton-Raphson Method"
    plot, U, U0 = analysis.newton_raphson_method()
    analysis.plot_results(plot, SIG_inf, E_0, L, S, U0, U, method)
