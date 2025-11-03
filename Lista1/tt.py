import numpy as np
import matplotlib.pyplot as plt

def newton_raphson_traction(F_ext, K_func, u0, tol=1e-4, max_iter=100000):
    """
    Solves a system of nonlinear equations for a tractioned bar using the Newton-Raphson method,
    incorporating boundary conditions.
    
    Parameters:
    F_ext : numpy array
        The external force vector [f1, f2].
    K_func : function
        Function that returns the stiffness matrix based on the current displacements.
    u0 : numpy array
        Initial guess for the displacements [u1, u2].
    tol : float
        Tolerance for the convergence criterion.
    max_iter : int
        Maximum number of iterations allowed.

    Returns:
    u : numpy array
        Approximate solution to the displacement system.
    """
    
    # Apply boundary condition: u1 is fixed (u1 = 0)
    u = u0
    u[0] = 0  # Enforcing u1 = 0 for the boundary condition
    
    for i in range(max_iter):
        K_u = K_func(u)  # Stiffness matrix based on the current displacements
        
        # Internal force vector based on current displacements
        F_int = np.dot(K_u, u)
        
        # Residual force vector
        residual = F_ext - F_int
        
        # Apply boundary condition again (no update to u1)
        residual[0] = 0  # No residual for the first equation since u1 is fixed
        
        # Check if the residual is small enough (i.e., forces are balanced)
        if np.linalg.norm(residual) < tol:
            print(f"Converged in {i+1} iterations.")
            return u
        
        # Solve for delta_u: K_u * delta_u = residual
        try:
            # Add a small regularization term to avoid singularity
            regularization = np.eye(2) * 1e-12  # Small value to stabilize the inversion
            delta_u = np.linalg.solve(K_u + regularization, residual)
        except np.linalg.LinAlgError:
            raise ValueError("Stiffness matrix is singular or ill-conditioned.")
        
        # Apply boundary condition again (no update to u1)
        delta_u[0] = 0  # Keep u1 = 0
        
        # Update the solution
        u = u + delta_u
    
    raise ValueError("Newton-Raphson method did not converge within the maximum number of iterations")


# Define the stiffness matrix function K(u)
def K_func(u, s, nu):
    """
    Stiffness matrix function for the tractioned bar system with nonlinear Young's modulus E(u) = sin(u).
    
    Parameters:
    u : numpy array
        Current displacements [u1, u2].
    s : float
        Scaling factor (related to element length or geometry).
    nu : float
        Material property (like Poisson's ratio or a nonlinearity).
    
    Returns:
    K : 2x2 numpy array
        The stiffness matrix based on the current displacements and nonlinearity.
    """
    
    # Nonlinear Young's modulus: E(u) = sin(u)
    E_u1 = np.sin(u[0])
    E_u2 = np.sin(u[1])
    
    # Preventing stiffness matrix from becoming zero if u is too small
    if abs(E_u1) < 1e-6:
        E_u1 = 1e-6  # Add a small threshold to avoid singularity
    
    if abs(E_u2) < 1e-6:
        E_u2 = 1e-6  # Add a small threshold to avoid singularity
    
    # Compute stiffness matrix based on the displacements
    senu_u1 = s * E_u1 * nu
    senu_u2 = s * E_u2 * nu
    
    # Stiffness matrix with different nonlinearity at each displacement
    return np.array([[senu_u1, -senu_u1], [-senu_u2, senu_u2]])


# Example usage
# Geometric property
s = 1.0  # Example length or geometry scaling factor

# Material property (Poisson's ratio or other constant property)
nu = 0.3  # Example material property (like Poisson's ratio)

# External force vector [f1, f2]
F_ext = np.array([0, -100])  # Apply only f2; f1 = 0 due to boundary condition

# Initial guess for the displacements [u1, u2]
u0 = np.array([0.0, 0.1])  # Initial guess (u1 is set to 0 due to the boundary condition)

# Define the stiffness matrix function with the nonlinearity E(u) = sin(u)
K = lambda u: K_func(u, s, nu)

# Solve the system using the adapted Newton-Raphson method
u_solution = newton_raphson_traction(F_ext, K, u0)
print("Displacement solution:", u_solution)

# Plotting the initial and final positions of the bar
def plot_solution(u_solution):
    """
    Plots the initial and deformed shape of the tractioned bar.
    
    Parameters:
    u_solution : numpy array
        Final displacement solution [u1, u2].
    """
    
    # Node positions (initial and deformed)
    x_initial = [0, 1]  # Bar goes from x = 0 to x = 1 initially
    x_deformed = [0 + u_solution[0], 1 + u_solution[1]]  # Deformed position based on displacement

    plt.figure(figsize=(8,4))
    
    # Plot initial position (undeformed)
    plt.plot(x_initial, [0, 0], 'b-o', label='Initial Position (Undeformed)', markersize=10)
    
    # Plot deformed position
    plt.plot(x_deformed, [0, 0], 'r-o', label='Deformed Position', markersize=10)
    
    # Plot settings
    plt.title('Displacement of the Tractioned Bar')
    plt.xlabel('Position along the bar')
    plt.ylabel('Displacement')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    
    # Show the plot
    plt.show()

# Call the plot function to visualize the solution
plot_solution(u_solution)
