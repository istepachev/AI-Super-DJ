"""Read one verified original WAV without materializing a second disk copy.

All child decoding remains under the existing Media lease and admission.
This adapter only serves exact retained PCM; no mixing or stretching happens.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib,io,zipfile
import soundfile as sf


@contextmanager
def read(logical,expected,media):
    import result_archive as store
    import archive_to_archive_blocks as archived
    import exact_block_bytes as blocks
    p=store.safe(Path(logical));media.slot.verify();media.slot.dispatch.assert_children_finished()
    if p.is_file():
        from postpremix_release import witness
        if witness(p)['sha256']!=expected:raise ValueError('Retained raw WAV identity changed')
        with sf.SoundFile(p)as f:yield f
        return
    row=store.rd().get(str(p))
    if not row or row['sha256']!=expected or row.get('verified_full_original_bytes')is not True:raise ValueError('No exact retained WAV proof')
    size=row['bytes'];codec=row['codec'];archive=store.safe(row['archive'])
    if codec=='wavpack_exact_wave_v1':
        from wavpack_archives import closed_archive
        if closed_archive(archive,row['archive_sha256']) is None:raise ValueError('Retained WavPack changed')
        data=archived.full_bytes(row,media,'read_sequential_accepted_wav');stream=io.BytesIO(data);del data
    elif codec=='exact_block_copy_v1':
        d=blocks.checked(row);base_bytes=int(d['base_bytes'])
        media.admission('read_sequential_exact_blocks',dict(maximum_new_bytes=0,peak_ram_bytes=max(512*1024**2,3*size+6*base_bytes+64*1024**2),finishing_bytes=0))
        stream=io.BytesIO()
        with zipfile.ZipFile(archive)as z,z.open('literal.bin')as literal,archived.open_base(d,media)as base:
            if blocks.reconstruct(d,base,literal,stream)!=expected:raise ValueError('Retained block PCM changed')
        stream.seek(0)
    else:raise ValueError('Unsupported exact retained container')
    try:
        if stream.getbuffer().nbytes!=size or hashlib.file_digest(stream,'sha256').hexdigest()!=expected:raise ValueError('Restored whole WAV bytes differ')
        stream.seek(0)
        with sf.SoundFile(stream)as f:yield f
    finally:stream.close()
