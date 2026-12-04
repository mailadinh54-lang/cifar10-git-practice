"""Fix torch-directml 0.2.5's Python 3.8/3.9 staticmethod default arguments.
Only changes the two known defaults in the current Python environment.
"""
import importlib.util
import sys
from pathlib import Path
if sys.version_info >= (3,10):
    print('Python >= 3.10: this compatibility fix is not needed.')
else:
    spec=importlib.util.find_spec('torch_directml')
    if spec is None:raise SystemExit('Install torch-directml==0.2.5.dev240914 first.')
    p=Path(spec.origin)
    source=p.read_text(encoding='utf-8')
    old='device_id = default_device()'
    new='device_id = torch_directml_native.get_default_device()'
    if source.count(old)==2:
        p.with_suffix('.py.before_cifar_compat').write_text(source,encoding='utf-8')
        p.write_text(source.replace(old,new),encoding='utf-8')
        print('Applied the two default-argument compatibility changes.')
    elif source.count(new)==2:print('Compatibility changes already applied.')
    else:raise SystemExit('Unrecognized package version: no files were changed.')
