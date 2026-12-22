"""Retain pre-existing review flags on both regular four-click revision paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from PIL import Image
from io14 import sha,ensure,read_mesh,read,digest,registration,commit
from mesh_change14 import mask,record

def revise(src,destination,create):
    p=Path(src)
    out=Path(destination)
    ensure(not out.exists()and not out.is_symlink(),'Select an unused destination')
    old,v,step,meta=read_mesh(p)
    old_flags=mask(p,v)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.preparing-',dir=out.parent)as tmp:
        generated=Path(tmp)/out.name
        create(generated)
        rec=read(generated/'rc14.json')
        new,live,spacing,reg=read_mesh(generated)
        ensure(rec['command']=='revise'and rec['input_hash']==digest(old)and rec['mesh_hash']==digest(new)
            and rec['patch_hash']==sha(generated/'change.npz')and rec['meta_hash']==sha(generated/'meta.json')
            and registration(reg)==registration(meta)and np.array_equal(v,live)and abs(spacing-step)<1.e-6,
            'Different revision input, support or registration')
        proposed=mask(generated,v)
        warn=proposed|old_flags
        patch=record(old,new,v,old_flags,warn,step)
        ensure(len(patch['index'])>0,'No edit')
        with np.load(generated/'change.npz',allow_pickle=False)as z:
            ensure(all(np.array_equal(z[k],patch[k])for k in ('index','before','after','original','updated')),
                   'Mismatch between mesh and patch')
        np.savez(generated/'change.npz',**patch)
        Image.fromarray(warn.astype('u1')*255).save(generated/'check.png')
        rec.update(review_version=1,source_warnings=int(old_flags.sum()),model_warnings=int(proposed.sum()),
                   warnings=int(warn.sum()),patch_hash=sha(generated/'change.npz'))
        (generated/'rc14.json').write_text(json.dumps(rec,allow_nan=False,indent=2),encoding='utf8')
        latest,valid,sc,m=read_mesh(p)
        ensure(np.array_equal(old,latest)and step==sc and meta==m and np.array_equal(old_flags,mask(p,valid)),
              'Original surface or warnings changed during review')
        ensure(read(generated/'rc14.json')==rec and np.array_equal(mask(generated,live),warn),'Review readback')
        commit(generated,out)
    return rec
