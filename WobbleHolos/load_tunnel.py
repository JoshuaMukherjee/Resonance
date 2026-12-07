from acoustools.Mesh import load_scatterer, get_edge_data, scale_to_diameter, get_centres_as_points

path = '../BEMMedia/'

mesh = load_scatterer(path+'LargeTunnel-Stand-lam2.stl')
scale_to_diameter(mesh, 0.16)
get_edge_data(mesh)
# mesh.show()
print(mesh.bounds())
centres = get_centres_as_points(mesh)
print(centres.shape[2])