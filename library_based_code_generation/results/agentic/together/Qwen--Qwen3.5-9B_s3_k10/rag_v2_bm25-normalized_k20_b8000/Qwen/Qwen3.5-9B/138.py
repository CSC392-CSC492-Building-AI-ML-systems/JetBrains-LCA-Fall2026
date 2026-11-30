import time
import numpy as np
import matplotlib.pyplot as plt
from fealpy import *
from fealpy.functionspace import *
from fealpy.mesh import *
from fealpy.elefun import *
from fealpy.elefunc import *
from fealpy.quadrule import *
from fealpy.linalg import *
from fealpy.model import *
from fealpy.linalg.cholesky import *
from fealpy.linalg.sparse import *
from fealpy.linalg.cholesky import cholesky_solve
from fealpy.linalg import solve_linear_system_2
from fealpy.linalg import LinearElasticityLFEMFastSolver
from fealpy.linalg import LinearElasticityRLFEMFastSolver
from fealpy.linalg import BoxDomainData2d
from fealpy.linalg import BoxBoundarySampler
from fealpy.linalg import LinearElasticityModel
from fealpy.linalg import linear_elasticity_matrix
from fealpy.linalg import strain
from fealpy.linalg import stress
from fealpy.linalg import displacement
from fealpy.linalg import boundary_box

class BoxDomain:
    def __init__(self, a, b, n=10):
        self.a = a
        self.b = b
        self.n = n
        self.mesh = None
        self.displacement = None
        self.strain = None
        self.stress = None
        self.source = None
        self.dirichlet_bc = None
        self.neumann_bc = None
        self.fracture_bc = None

    def init_mesh(self):
        self.mesh = TriangleMesh.init_box(self.a, self.b, self.n)

    def define_displacement(self, u):
        self.displacement = u

    def define_strain(self, e):
        self.strain = e

    def define_stress(self, s):
        self.stress = s

    def define_source(self, f):
        self.source = f

    def define_dirichlet_bc(self, bc):
        self.dirichlet_bc = bc

    def define_neumann_bc(self, bc):
        self.neumann_bc = bc

    def define_fracture_bc(self, bc):
        self.fracture_bc = bc

    def is_point_on_dirichlet_boundary(self, point):
        return point[0] == self.a or point[0] == self.b

    def is_point_on_neumann_boundary(self, point):
        return point[1] == self.a or point[1] == self.b

    def is_point_on_fracture_boundary(self, point):
        return False

class IterationCounter:
    def __init__(self):
        self.count = 0

    def increment(self):
        self.count += 1
        return self.count

class FastSolver:
    def __init__(self, A):
        self.A = A

    def precondition(self, x, b):
        return b

    def solve(self, b):
        return solve_linear_system_2(self.A, b)

# Initialize the box domain
a = 0.0
b = 1.0
n = 10
domain = BoxDomain(a, b, n)

# Create the mesh
domain.init_mesh()

# Define the Lagrange finite element space
space = LagrangeFiniteElementSpace(domain.mesh, [2, 2])

# Define the Dirichlet and Neumann boundary conditions
dirichlet_bc = BoxBoundarySampler(domain.mesh, domain.a, domain.b, [0, 1])
neumann_bc = BoxBoundarySampler(domain.mesh, domain.a, domain.b, [0, 1])

# Create a function for the solution
u = Function(space)

# Compute the stiffness matrix and the linear elasticity matrix
A = linear_elasticity_matrix(space, domain.mesh, LinearElasticityModel())

# Set up the source vector
f = Function(space)
f.data[:] = 1.0

# Apply the boundary conditions to the system of equations
A = apply_for_other_space(A, space, dirichlet_bc)

# Print the shape of the matrix
print("Shape of the matrix:", A.shape)

# Solve the system of equations using the fast solver
solver = FastSolver(A)
start_time = time.time()
u.data = solver.solve(f.data)
end_time = time.time()

# Print the time it took to solve the system
print("Time taken to solve the system:", end_time - start_time)

# Plot the original mesh
plt.figure()
plt.plot(domain.mesh.vertices[:, 0], domain.mesh.vertices[:, 1], 'o')
plt.plot(domain.mesh.cells[:, 0], domain.mesh.cells[:, 1], 'k-')
plt.show()