"""Build the exact depth/instance renderer from project sources. Run inside the experiment directory."""
from pathlib import Path
import subprocess,sys
d=Path(__file__).resolve().parent
src=d.parent/'2026-12-29-coupled/code/render.py'
tool=d.parent/'2026-12-29-reframe/code/condition.py'
dest=Path(sys.argv[1])
subprocess.run([sys.executable,tool,src,dest],check=True)
s=dest.read_text().replace('street(b,V,intr)','b').replace('from coupled_camera import project','from angle30 import project')
dest.write_text(s)
