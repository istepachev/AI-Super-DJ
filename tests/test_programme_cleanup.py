import hashlib

import numpy as np
import pytest
import soundfile as sf

from superdj.programme_cleanup import retire_completed_pcm


def test_programme_pcm_retired_only_after_exact_complete_witness(tmp_path):
    root = tmp_path/'programme'/'run-owned'
    work = root/'attempt-002'
    render = work/'render'
    render.mkdir(parents=True)
    earlier = root/'attempt-001'/'render'
    earlier.mkdir(parents=True)
    prepared = root/'prepared'/'prepared'
    prepared.mkdir(parents=True)
    pcm = np.arange(20, dtype='<f4').reshape(10, 2)/40
    sf.write(work/'premix.wav', pcm, 8000, subtype='FLOAT')
    for folder in (render, earlier, prepared):
        (folder/'deck.wav').write_bytes(b'derived only')
        (folder/'witness.json').write_text('{}', encoding='utf8')
    external = tmp_path/'source.wav'
    external.write_bytes(b'original')
    rendered = {'total_frames':10, 'sample_rate':8000, 'channels':2,
                'assembly_verification':{'verified':True, 'frames':10,
                    'pcm_sha256':hashlib.sha256(pcm.astype('<f4').tobytes()).hexdigest()}}
    invalid = {**rendered, 'assembly_verification':{**rendered['assembly_verification'], 'verified':False}}
    with pytest.raises(ValueError):
        retire_completed_pcm(root,work,invalid)
    assert all((folder/'deck.wav').exists() for folder in (render,earlier,prepared))
    receipt=retire_completed_pcm(root,work,rendered)
    assert len(receipt['retired'])==3
    assert all(not (folder/'deck.wav').exists() and (folder/'witness.json').exists()
               for folder in (render,earlier,prepared))
    assert (work/'premix.wav').is_file() and external.read_bytes()==b'original'
