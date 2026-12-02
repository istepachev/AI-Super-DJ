import hashlib,io
from contextlib import contextmanager
import numpy as np
import soundfile as sf
from superdj.render import _copy_region
from superdj.integrity import WitnessWriter
from sequential_segments import Piece,append_program


def test_original_assembly_equivalence():
    rate=48000;rng=np.random.default_rng(89);raw={}
    def add(name,samples):
        f=io.BytesIO();sf.write(f,samples,rate,format='WAV',subtype='FLOAT');raw[name]=f.getvalue();return hashlib.sha256(raw[name]).hexdigest()
    @contextmanager
    def reader(name,h):
        assert hashlib.sha256(raw[name]).hexdigest()==h
        with sf.SoundFile(io.BytesIO(raw[name]))as f:yield f
    arrays=[rng.uniform(-.7,.7,(n,2)).astype('float32')for n in (1000,1100,1200)]
    overlap=(arrays[0][-100:]*.3+arrays[1][:100]*.7).astype('float32');oh=add('mix',overlap);oph=hashlib.sha256(overlap.astype('<f4').tobytes()).hexdigest();hashes=[add(str(i),a)for i,a in enumerate(arrays)]
    pieces=[Piece('a','0',hashes[0],1000,0,100,None,None,None),Piece('b','1',hashes[1],1100,100,0,'mix',oh,oph,3),Piece('c','2',hashes[2],1200,0,0,None,None,None)]
    old=io.BytesIO();new=io.BytesIO()
    with sf.SoundFile(old,'w',samplerate=rate,channels=2,format='WAV',subtype='FLOAT')as f:
        expected=WitnessWriter(f)
        for p in pieces:
            with reader(p.audio,p.audio_sha256)as deck:
                if p.incoming:
                    deck.read(p.incoming,dtype='float32',always_2d=True)
                    with reader(p.overlap,p.overlap_sha256)as mix:expected.write(mix.read(dtype='float32',always_2d=True))
                _copy_region(deck,expected,p.frames-p.incoming-p.outgoing,fade_in=not p.incoming,fade_out=not p.outgoing,trailing_silence_frames=p.trailing_silence_frames)
    with sf.SoundFile(new,'w',samplerate=rate,channels=2,format='WAV',subtype='FLOAT')as f:
        actual=WitnessWriter(f);assert append_program(pieces,actual,reader)==3200
    assert actual.digest.hexdigest()==expected.digest.hexdigest()and new.getvalue()==old.getvalue()
    from dataclasses import replace
    corrupted=list(pieces);corrupted[1]=replace(corrupted[1],overlap_pcm_sha256='0'*64)
    with sf.SoundFile(io.BytesIO(),'w',samplerate=rate,channels=2,format='WAV',subtype='FLOAT')as f:
        try:append_program(corrupted,WitnessWriter(f),reader)
        except ValueError as e:assert 'PCM identity' in str(e)
        else:raise AssertionError('Changed overlap checksum was not rejected')


if __name__=='__main__':test_original_assembly_equivalence();print('Exact stock assembly equivalence and negative overlap test passed')
