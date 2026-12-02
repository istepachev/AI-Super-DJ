"""Reserve the full peak of serial original mastering and verified export."""
from task_storage import check
def reserve_finishing(state):
 from superdj.resources import admit_master
 import soundfile as sf
 info=sf.info(state['premix']);estimate=admit_master(info.frames,info.samplerate,info.channels)
 pcm24=info.frames*info.channels*3
 # Original master_set reserves its complete DOUBLE scratch plus PCM_24 output.
 # stream_master's TemporaryDirectory is closed before finish_verified starts.
 # Keep the previous conservative entire export/copy allowance in that phase.
 master_phase=int(estimate['temporary_pcm_bytes_estimate'])+pcm24+1024**3
 export_phase=pcm24+info.frames*info.channels*(4*2+3*3)+1024**3
 return check(max(master_phase,export_phase))
