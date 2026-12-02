"""Conservative disk bound from actual, pinned serial finishing lifetimes.

No mastering algorithm, original resource admission, export or QA changes.
Only the additional per-task reservation uses mutually exclusive file phases.
"""
from pathlib import Path
import hashlib

PIN={
 'stream_master.py':'aea9a4709c2fa6f754a5e4910df53bc879b37e4c150466fc007abfc08cec9455',
 'adapters.py':'d9e29a9a1606011adba5fe6df94bc9b83f366926aef468741aa708723cf76fda',
 'resources.py':'78e8c3033c3ce4d5de87f5237ce11a40c4a488cd5395e4aa36907a70d12e70d3',
 'checkpoints.py':'9efb99a193ac63005df31b4d403741d54891d3d7d3337ce14493c3a7fc5b82a0',
 'finishing.py':'ef19f531930c61a7a666ce4969116635a688e9ebe88e83994d4d2d1ae1fb5576',
 'quality.py':'2934a613d6d4d6d4b835301ab2c7040fbad258706ba0470aa0d05288a08ff928',
}
GIB=1024**3

def required(state):
    import superdj.resources as resources
    import soundfile as sf
    code=Path(resources.__file__).resolve().parent
    for name,h in PIN.items():
        with (code/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,f'Unreviewed finishing implementation: {name}'
    info=sf.info(state['premix']);assert info.channels==2 and info.frames>0
    options=state['receipt']['finishing_options'];assert options['mp3'] is False and options.get('overwrite',False) is False
    estimate=resources.admit_master(info.frames,info.samplerate,info.channels);n=info.frames
    assert estimate['mode']=='bounded'
    # Original highpass writes one stereo float64 file (16n). Lookahead
    # creates mono float64 envelope (8n), then a stereo limited file (16n).
    # Envelope is closed and unlinked before returning; filtered is then
    # closed and unlinked before reactive creates guarded stereo (16n).
    # Limited is closed and unlinked before output receives 24-bit PCM (6n).
    # Thus worst actual live PCM is highpass+envelope+limited = 40n, NOT
    # three whole stereo float64s plus a simultaneous completed master.
    # Preserve both original 1-GiB safety margins; header/log overhead fits.
    master_phases=dict(highpass=16*n,lookahead=40*n,reactive=32*n,dither=22*n)
    master_peak=max(master_phases.values())+2*GIB
    # Keep the entire earlier conservative export/copy reserve verbatim.
    # No master scratch survives the TemporaryDirectory before export.
    export_peak=info.frames*info.channels*3+info.frames*info.channels*17+GIB
    return dict(required=max(master_peak,export_peak),master_peak=master_peak,export_peak=export_peak,master_phases=master_phases,original_generic_admission=estimate['temporary_pcm_bytes_estimate'],unchanged_audio_and_global_admission=True)

def reserve_finishing(state):
    from task_storage import check
    return check(required(state)['required'])
