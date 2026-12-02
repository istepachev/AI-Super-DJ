"""Exact, source-local window refusal; never an acoustic result."""
class CueWindowRefusal(ValueError):
 def __init__(self,message,source_id,region,context_sha256):
  super().__init__(message);self.source_id=source_id;self.region=region;self.context_sha256=context_sha256
 def payload(self):return dict(source_id=self.source_id,region=self.region,context_sha256=self.context_sha256)

class IndependentCueFailures:
 def __init__(self):self.incoming={};self.saved_incoming_tests=0
 def refuses_incoming(self,cue):
  if cue in self.incoming:self.saved_incoming_tests+=1;return True
  return False
 def observe(self,error,outgoing_id,incoming_id,cue):
  if isinstance(error,CueWindowRefusal):
   if error.source_id==outgoing_id and error.region=='tail':return 'skip_outgoing_combinations'
   if error.source_id==incoming_id and error.region=='head':self.incoming[cue]=error.payload();return 'skip_incoming_combination'
  return 'continue'
