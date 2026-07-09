import os
import sys

site = r'C:\Users\kandu\AppData\Roaming\Python\Python314\site-packages'
os.makedirs(os.path.join(site, 'deepspeed', 'accelerator'), exist_ok=True)
os.makedirs(os.path.join(site, 'deepspeed', 'runtime', 'engine'), exist_ok=True)
os.makedirs(os.path.join(site, 'deepspeed', 'runtime', 'utils'), exist_ok=True)

with open(os.path.join(site, 'deepspeed', '__init__.py'), 'w') as f:
    f.write('class DeepSpeedConfig: pass\n')
    
with open(os.path.join(site, 'deepspeed', 'accelerator', '__init__.py'), 'w') as f:
    f.write('def get_accelerator():\n    return type("A", (), {"device_name": lambda s: "cuda", "current_device_name": lambda s: "cuda:0"})()\n')
    
with open(os.path.join(site, 'deepspeed', 'runtime', 'engine', '__init__.py'), 'w') as f:
    f.write('class DeepSpeedEngine: pass\n')
    
with open(os.path.join(site, 'deepspeed', 'runtime', 'utils', '__init__.py'), 'w') as f:
    f.write('def clip_grad_norm_(): pass\n')

print("Mock deepspeed created!")
