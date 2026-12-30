"""Test a reversible local sheet response to the solver's 16 signed gaps."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
needle='        xyz[:,1]-=W@X(corners)+gap'
assert s.count(needle)==1
s=s.replace(needle, '''        # Only axial contact travel at existing support nodes, in the body frame.
        local=nodes.copy()
        local[:,2]-=.56+corners
        height=local@M[2]+center[2]
        extra_travel=np.minimum(.032,np.maximum(0.,-height)/max(.4,-M[2,2]))
        xyz[:,1]-=W@X(corners+extra_travel)+gap''')
Path(sys.argv[2]).write_text(s)
