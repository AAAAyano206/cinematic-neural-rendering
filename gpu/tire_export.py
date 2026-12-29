import numpy as np, sys
from cinematic_vehicle_dynamics.footprint import tread_world
pack=np.load(sys.argv[1]);z=pack['teacher']
mounts=pack.get('mounts',np.zeros((480,4,3)))
np.savez_compressed(sys.argv[2],world=np.array([tread_world(row, '--rigid' not in sys.argv,m) for row,m in zip(z,mounts)],dtype='f'))
