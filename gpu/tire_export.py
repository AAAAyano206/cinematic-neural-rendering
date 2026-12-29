import numpy as np, sys
from cinematic_vehicle_dynamics.footprint import tread_world
z=np.load(sys.argv[1])['teacher']
np.savez_compressed(sys.argv[2],world=np.array([tread_world(row, '--rigid' not in sys.argv) for row in z],dtype='f'))
