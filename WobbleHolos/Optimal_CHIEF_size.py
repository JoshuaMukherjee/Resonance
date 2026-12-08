from acoustools.Mesh import load_scatterer, get_edge_data, scale_to_diameter, get_tetra_centroids, get_CHIEF_points, centre_scatterer, get_normals_as_points
from acoustools.BEM import get_cache_or_compute_H, propagate_BEM_pressure, compute_A, augment_A_CHIEF, compute_H
from acoustools.Utilities import TOP_BOARD, create_points, device, DTYPE
from acoustools.Solvers import kd_solver

import numpy as np
import torch

path = '../BEMMedia/'

mesh = load_scatterer(path+'LargeTunnel-lam2.stl')
centre_scatterer(mesh)
scale_to_diameter(mesh, 0.16)
get_edge_data(mesh)

tetra = get_tetra_centroids(mesh)
M = tetra.shape[2]

sample_points = get_tetra_centroids(mesh, seed = 100)
perm = torch.randperm(sample_points.size(2))
idx = perm[:200]
samples = sample_points[:,:,idx]


board = TOP_BOARD
x = kd_solver(create_points(1,1,0,0,0), board =board)

# space = [1,2,3,4,5, 10,20,30,40, 50, 75, 100, 200, 500, 800, 1000, 2000, 3000, 5000, 10000]
space = [-1, 100, 1000, 11000]
print(space)

ps = []
pressures = []
stds = []

startA = compute_A(mesh)

areas = torch.tensor(mesh.celldata["Area"], dtype=DTYPE, device=device)
centres = torch.tensor(mesh.cell_centers().points, dtype=DTYPE, device=device)
norms = get_normals_as_points(mesh, permute_to_points=False)

TRIALS = 2

for i in space:
    
    pressure_ts = []
    
    for t in range(TRIALS):
        print(t, i, end='\r')
        m = i
        # print(m)
        perm = torch.randperm(tetra.size(2))
        idx = perm[:m]
        internal_points = tetra[:,:,idx]
        # H_CHIEF = get_cache_or_compute_H(mesh, board, path=path, use_cache_H=False, internal_points=internal_points, method='OLS')
        A = augment_A_CHIEF(startA, internal_points, scatterer=mesh, centres=centres, areas=areas, norms=norms)
        H_CHIEF = compute_H(mesh, board, A=A, internal_points=internal_points, use_LU=False, use_OLS=True)

        pressure = propagate_BEM_pressure(x, sample_points, mesh, board, H=H_CHIEF)
        
        pressure_ts.append(pressure.mean().item())
        
        ps.append(m)
    
    pressures.append(sum(pressure_ts) / TRIALS)
    stds.append(np.std(pressure_ts))
    
    
    
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 20, 'font.family' : 'times',})


space = np.array(space)
space[space == -1] = M

plt.plot(space, pressures)

top = np.array(pressures) + np.array(stds)
bottom = np.array(pressures) - np.array(stds)


plt.fill_between(space, top, bottom, alpha = 0.3)
    
    
    
plt.xlabel("Internal Points")
plt.ylabel("Mean internal Pressure at 200 points (Pa)")

plt.show()