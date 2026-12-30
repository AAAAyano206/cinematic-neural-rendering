"""Only change obstacle reflectance in object space before visibility testing."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
key='    block=X(barrier())'
assert s.count(key)==1
s=s.replace(key,'''    concrete=barrier()
    loc=concrete[:,:3]-[63.913088,-.495379,0.]
    along=loc@np.array([np.cos(.79261874715),np.sin(.79261874715),0.])
    yellow=(np.floor((along+loc[:,2]*.6)/.235).astype(int)%2)==0
    scale=concrete[:,3:].mean(axis=1).clip(35,190)/170.
    concrete[:,3:]=np.where(yellow[:,None],np.array([247.,186.,24.]),np.array([36.,34.,29.]))*scale[:,None]
    block=X(concrete)''')
Path(sys.argv[2]).write_text(s)
