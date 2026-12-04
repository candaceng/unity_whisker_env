"""Run the adjacent repo's actual parser helpers, without its training imports."""
import ast
import csv
import hashlib
import json
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from PIL import Image
import torch

source=Path('C:/Users/User/Documents/Mouse_CNN/mousenet/whisker/util.py')
selected={'_load_source_manifest','_trial_entries','_load_right_only_trial'}
tree=ast.parse(source.read_text())
module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in selected],type_ignores=[])
namespace=dict(globals(),RIGHT_WHISKER_COUNT=30,SOURCE_FRAME_COUNT=51,TACTILE_COLUMNS=('s','theta_deg'),IMAGE_SIZE=(64,64))
exec(compile(module,str(source),'exec'),namespace)
roots=[Path('Data/GuyotonMatchedGaussian_20261105_50perclass'),Path('Data/PretrainingMatchedGaussian_20261105_100k')]
report={}
for root in roots:
    archive=next(root.glob('*/batch_0.zip'))
    with zipfile.ZipFile(archive) as z:
        fmt=namespace['_load_source_manifest'](z,archive)
        trials=namespace['_trial_entries'](z,fmt,archive)
        for tid,im,ta in trials:
            image,tactile=namespace['_load_right_only_trial'](z,im,ta)
            assert tuple(image.shape)==(1,64,64) and tuple(tactile.shape)==(30,51,2)
        report[root.name]=dict(archive=str(archive),trials_checked=len(trials),status='accepted by actual Mouse_CNN parser helpers',image_shape=[1,64,64],tactile_shape=[30,51,2])
report['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
Path('Data/MatchedGaussian_20261105_plan/preprocessing_compatibility.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
