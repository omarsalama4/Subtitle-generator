import importlib, traceback, sys, os

print('cwd:', os.getcwd())
print('sys.path[0:6]:', sys.path[:6])
print('Listing current dir:')
for p in sorted(os.listdir('.')):
    print(' -', p)
proj_root = os.path.abspath(os.getcwd())
print('Project root assumed:', proj_root)
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)
    print('Inserted project root into sys.path')
print('sys.path[0:6]:', sys.path[:6])

try:
    mod = importlib.import_module('translator')
    print('Loaded translator module at', getattr(mod, '__file__', None))
    print('Has CredentialError:', hasattr(mod, 'CredentialError'))
    if hasattr(mod, 'CredentialError'):
        print('CredentialError repr:', repr(mod.CredentialError))
    names = sorted(name for name in dir(mod) if not name.startswith('_'))
    print('Public names:', names)
except Exception:
    traceback.print_exc()
    sys.exit(1)
