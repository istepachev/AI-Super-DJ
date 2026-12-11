"""Exact local metadata index for the ordered SuperDJ ladder (no audio writes).

The existing renderer is the authority.  This module only proves necessary
negative conditions for a locked, ordinary shared-SYNC candidate.  Positive,
unsupported and unknown cases still call the unmodified full geometry preview,
then all original source, overlap, mastering and delivery gates.
"""
from collections import Counter, OrderedDict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import pickle
import sqlite3

VERSION = "exact-local-cue-matrix-v2"
FROZEN_SHA = "1593ce790e7887fa78e678c1e225cbc4efd07a4fe2a49e4b90d322ea642b8a9e"
BASE_SHA = "f7ba250c5c90a9341198e1b13f3ae608cd67ff1d2c1c5c6ae83ed10ec075d32a"
FINITE_SHA = "b733476bdb9f036ae1fe09f76704031eb3080fda71c507dc7de0c884515e159c"
RENDER_SHA = "111f1a5578f8f269c00b946d06be907797642f582214439923d17c0c5e330ff8"
SYNC_SHA = "920984eeea11e832bb5814567a63fa6d9bb2466a67f67025b5865588b34386c5"
FACTORY_SHA = "16969772a5d9da7ebcffda89a10a8083e25d7227ab60a044268800cd38776e6d"
PACING_SHA = "8abbb3423ff7b56438a73305730ab054b8f88896eb370ce59434796aa9b6cc5d"
CHAPTER_SHA = "a3318c11bcf02a3e106d8e4d7ec40cb67f835bdfb4b02e55cf72eeaeb0f9fe91"
RUNTIME_KERNEL_SHA = "f0847a287cb1bca569b752955302e0feff9b32263f05c776fbec8048360d0f91"
CHAPTER_OUT = "CUE chapter requires another boundary within original 3–4 minute pacing"
CHAPTER_IN = "Incoming CUE leaves insufficient chapter capacity with its existing outgoing clock; choose an earlier entrance"
_scope = ContextVar("exact_local_cue_matrix", default=None)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(*values):
    # No pickle is loaded: this is only a deterministic in-memory content key.
    return hashlib.sha256(pickle.dumps((VERSION, values), protocol=5)).hexdigest()


def record_key(record):
    # Exact read set of pinned _grid, _local_validation_possible,
    # _select_window/_choose_window, _warp_anchors and the frozen edge loop.
    # Preserve the entire grid and CUE candidates, including neural estimates.
    # Metadata unrelated to geometry (e.g. the vocal waveform's path) cannot
    # invalidate the local numerical evidence. Actual PCM is *not* cached here.
    fields = ("id", "bpm", "duration", "duration_seconds", "beats", "downbeats",
              "grid", "grid_status", "grid_confidence", "meter", "cue_candidates",
              "playback_intent", "timeline_edit")
    return key(tuple((name, record[name]) for name in fields if name in record))


class Memo:
    def __init__(self, name, maximum, metrics):
        self.name, self.maximum, self.metrics = name, maximum, metrics
        self.data = OrderedDict()

    def get(self, binding, producer):
        if binding in self.data:
            self.metrics[self.name + "_hit"] += 1
            self.data.move_to_end(binding)
            return self.data[binding]
        self.metrics[self.name + "_miss"] += 1
        value = producer()
        self.data[binding] = value
        if len(self.data) > self.maximum:
            self.data.popitem(last=False)
            self.metrics[self.name + "_evicted"] += 1
        return value


@dataclass(frozen=True)
class Reject:
    reason: str
    kind: str
    context_sha256: str
    source_id: str
    role: str
    details: dict

    def proof(self):
        return dict(kind=self.kind, reason=self.reason,
                    context_sha256=self.context_sha256, source_id=self.source_id,
                    role=self.role, version=VERSION, **self.details)


class ProofStore:
    """Optional bounded, run-owned metadata store (no PCM).

    The consumer supplies a path in its own authorized work root. Cache rows
    bind the exact module and pinned kernels; a corrupt record is a miss, never
    a musical refusal. Commit in small batches, not one fsync per CUE.
    """
    def __init__(self, path, *, maximum=32768):
        self.db = sqlite3.connect(str(path), timeout=2.)
        self.maximum = maximum
        self.namespace = key(sha(__file__), FROZEN_SHA, BASE_SHA, FINITE_SHA, RENDER_SHA,
                             SYNC_SHA, FACTORY_SHA, PACING_SHA, CHAPTER_SHA)
        self.pending = 0
        self.db.execute("PRAGMA temp_store=MEMORY")
        # Bound the metadata file independently of entry count. An existing
        # larger store remains readable, but SQLite will not grow it further.
        page_size=self.db.execute("PRAGMA page_size").fetchone()[0]
        self.db.execute("PRAGMA max_page_count="+str(max(1,(64*1024*1024)//page_size)))
        self.db.execute("CREATE TABLE IF NOT EXISTS cue_proofs (ns TEXT, binding TEXT, payload TEXT, sum TEXT, PRIMARY KEY(ns,binding))")
        self.db.commit()

    def get(self, binding):
        try:
            row = self.db.execute("SELECT payload,sum FROM cue_proofs WHERE ns=? AND binding=?", (self.namespace,binding)).fetchone()
            if row is None or len(row[0])>65536 or key(self.namespace,binding,row[0])!=row[1]:
                return None
            raw=json.loads(row[0]);value=Reject(**raw)
            return value if value.kind in {"exact_local_window", "exact_local_chapter"} else None
        except (sqlite3.Error, ValueError, TypeError, KeyError):
            return None

    def put(self, binding, result):
        try:
            payload=json.dumps(vars(result), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if len(payload)>65536:return
            self.db.execute("INSERT OR IGNORE INTO cue_proofs VALUES (?,?,?,?)", (self.namespace,binding,payload,key(self.namespace,binding,payload)))
            self.pending += 1
            if self.pending >= 128:self.flush()
        except (sqlite3.Error, ValueError, TypeError):
            # This optional cache is not required to calculate exact positives
            # or negatives. Never reinterpret its failure as musical rejection.
            return

    def flush(self):
        try:
            excess=self.db.execute("SELECT MAX(0,COUNT(*)-?) FROM cue_proofs",(self.maximum,)).fetchone()[0]
            if excess:
                self.db.execute("DELETE FROM cue_proofs WHERE rowid IN (SELECT rowid FROM cue_proofs ORDER BY rowid LIMIT ?)",(excess,))
            self.db.commit();self.pending=0
        except sqlite3.Error:
            self.db.rollback();self.pending=0

    def close(self):
        self.flush();self.db.close()


def edge_key(edge):
    if edge is None:return None
    return {k:v for k,v in edge.items() if k not in {
        "mid_energy_mode", "mid_handoff_bars", "bass_handoff_beats",
        "handoff_windows", "whole_spectrum_handoff", "difficult_transition",
        "finite_variant_id"}}


def _window_key(window):
    if window is None:
        return None
    # _warp_anchors reads times, clock, target_bpm and frames; include the full
    # original window (including provenance) to keep future changes conservative.
    return key(window)


class CueMatrix:
    """Independent exact window + full-deck frame matrix, lazy by CUE.

    A head/tail cell is computed once for its source, CUE, duration and exact
    geometry controls, irrespective of EQ/middle/bass/handoff method.  A deck
    cell uses its own two windows and source span.  Neither uses the unrelated
    programme plan.  A new source/map/trim changes the key; no musical debt is
    modified.  Retain bounded metadata only, no decoded PCM.
    """
    def __init__(self, stock, sync, preview, *, enforce_pins=True, store=None):
        self.stock, self.sync, self.preview = stock, sync, preview
        try:
            runtime=hashlib.sha256(''.join(inspect.getsource(f) for f in (stock._grid,stock._select_window,stock._warp_anchors)).encode()).hexdigest()
        except (OSError,TypeError,AttributeError):runtime=None
        self.enabled = not enforce_pins or (sha(stock.__file__) == RENDER_SHA
            and sha(sync.__file__) == SYNC_SHA and runtime==RUNTIME_KERNEL_SHA)
        self.metrics = Counter()
        self.store = store
        self.cells = Memo("pair_cell", 65536, self.metrics)
        self.grids = Memo("grid", 192, self.metrics)
        self.windows = Memo("window", 16384, self.metrics)
        self.clock = Memo("clock", 1024, self.metrics)
        self.neighbors = Memo("neighbor_edge", 2048, self.metrics)
        self.frames = Memo("deck_frames", 32768, self.metrics)

    def _grid(self, record, signature, confidence):
        return self.grids.get(key(signature, confidence),
                              lambda: self.stock._grid(record, confidence))

    def _window(self, record, signature, grid, *, role, cue, count, beat_count,
                rate, trim, limit, confidence):
        args = dict(region=role, count=count, beat_count=beat_count,
                    locked_cue_seconds=cue, target_bpm=float(record["bpm"]),
                    sample_rate=rate, max_trim_seconds=trim,
                    max_local_warp_change=limit,
                    minimum_grid_confidence=confidence)
        binding = key(signature, args)

        def produce():
            try:
                # _select_window is the exact unchanged stock implementation.
                return self.stock._select_window(record, grid, **args)
            except self.stock.RenderError as exc:
                return Reject(str(exc), "exact_local_window", binding,
                              record["id"], role,
                              dict(cue=cue, count=count, beat_count=beat_count,
                                   controls=args, source_record_sha256=signature))

        value = self.windows.get(binding, produce)
        return value if isinstance(value, Reject) else deepcopy(value)

    def _neighbor(self, plan, by, files, edge, controls, trim, output, directory):
        """Run unchanged geometry for ONE adjacent edge, not all programme.

        All its original geometry inputs stay binding.  The original renderer
        expands both trim caps to the largest source duration in the programme;
        pass that already resolved cap even in the two-source view.
        """
        if edge is None:
            return None
        a, b = edge["from"], edge["to"]
        if any(by[i].get("timeline_edit") for i in (a, b)):
            return None
        local = {**plan, "order": [a, b],
                 "sections": {i: plan["sections"][i] for i in (a, b)},
                 "edges": [edge]}
        # Metadata-only snapshots; preserve complete edge and user locks.
        # Remove only fields known independent of source window calculation;
        # keep native-switch authorization EXACT, it is verified below too.
        edge_geometry = edge_key(edge)
        effective = dict(controls, max_intro_trim_seconds=trim,
                         max_outro_trim_seconds=trim)
        stable = {k: v for k, v in effective.items() if not callable(v)}
        # In the pinned metadata preview, sections are used ONLY for their
        # truthiness when expanding trim limits. The edge loop does not read
        # section coordinates: it uses its own cue_locks. Moving the opposite
        # endpoint must not regenerate this neighbor window.
        binding = key(record_key(by[a]), record_key(by[b]), edge_geometry,
                      bool(local["sections"]), plan.get("style"), plan.get("constraints"),
                      stable)

        def produce():
            try:
                g = self.preview(local, [by[a], by[b]], {i: files[i] for i in (a, b)},
                                 output, directory, **effective)
            except (ValueError, self.stock.RenderError):
                return None  # unknown; run the original full plan for this case
            transition = g["transitions"][0]
            return (deepcopy(g["head"][b]), deepcopy(g["tail"][a]),
                    transition["overlap_frames"], transition.get("mode"),
                    deepcopy(transition.get("vinyl_curve")))

        return self.neighbors.get(binding, produce)

    def _deck(self, record, signature, section, head, tail, incoming_frames,
              outgoing_frames, vinyl_curve, controls, floor, *, role):
        rate = controls["sample_rate"]
        first, last = section["start"], section["end"]
        cap = .4 if (head and head.clock or tail and tail.clock) else controls.get("max_tempo_change", .06)
        local_limit = controls.get("max_local_warp_change", .15)
        ramp = controls.get("tempo_ramp_seconds", 15.)
        binding = key(signature, first, last, _window_key(head), _window_key(tail),
                      incoming_frames, outgoing_frames, vinyl_curve, rate, cap,
                      local_limit, ramp, section.get("maximum_play_seconds", 300.))

        def produce():
            try:
                if head or tail:
                    result = self.stock._warp_anchors(record, trim_start=first,
                        trim_end=last, source_frames=round((last-first)*rate),
                        sample_rate=rate, head=head, tail=tail, max_tempo_change=cap,
                        max_local_warp_change=local_limit, tempo_ramp_seconds=ramp)
                    played = result["output_frames"]/rate
                else:
                    played = last-first
                if vinyl_curve is not None:
                    played += (outgoing_frames-vinyl_curve["source_frames_required"])/rate
                solo = played-(incoming_frames+outgoing_frames)/rate
                return played, solo, played-outgoing_frames/rate
            except self.stock.RenderError:
                return None  # keep original typed failure order for warp errors

        result = self.frames.get(binding, produce)
        if result is None:
            return None
        played, solo, chapter = result
        # The existing recompute body/full-play constraint runs before the
        # chapter constraint.  Do not change the selector's failure precedence.
        if solo < 8 or not 60 <= played <= section.get("maximum_play_seconds", 300)+.05:
            return None
        enough = record["duration"] >= 180. and not record.get("playback_intent")
        if (role == "tail" and (chapter > 240.05 or (enough and chapter < floor))) or (
            role == "head" and enough and chapter < floor):
            return Reject(CHAPTER_OUT if role == "tail" else CHAPTER_IN,
                          "exact_local_chapter", key(binding, floor, role),
                          record["id"], role,
                          dict(chapter_seconds=chapter, minimum_seconds=floor,
                               played_seconds=played, solo_seconds=solo,
                               exact_nominal_frames_binding=binding))
        return None

    def check(self, plan, rows, files, pair, controls, output, directory,
              *, protected=(), floors=None):
        """Return Reject or None.  None never certifies audio or geometry."""
        self.metrics["queries"] += 1
        if not self.enabled:return None
        try:
            a,b=pair;pos=plan["order"].index(a);edges=plan["edges"]
            active=edges[pos]
            if (active["from"],active["to"])!=pair or active.get("transition_policy")!="sync" or not active.get("finite_variant_id"):
                return None
            neighbors=edges[max(0,pos-1):min(len(edges),pos+2)]
            ids=tuple(dict.fromkeys(i for edge in neighbors for i in (edge["from"],edge["to"])))
            by={r["id"]:r for r in rows}
            if any(by[i].get("timeline_edit") for i in ids):return None
            # All four locally incident sources/three edges; NOT whole plan.
            # Separate windows/frames retain still finer-grained identities.
            resolved_trim=max(float(r.get("duration",r.get("duration_seconds"))) for r in rows)
            sections=tuple((i,tuple((f,plan["sections"][i].get(f)) for f in ("start","end","maximum_play_seconds"))) for i in pair)
            binding=key(pair,tuple(record_key(by[i]) for i in ids),tuple(edge_key(e) for e in neighbors),
                        sections, (pos==0,pos+1==len(edges)), resolved_trim,
                        plan.get("style"),plan.get("constraints"),
                        {k:v for k,v in controls.items() if not callable(v)},
                        tuple(i in protected for i in pair), tuple((floors or {}).get(i,179.95) for i in pair))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

        def produce():
            if self.store is not None:
                retained=self.store.get(binding)
                if retained is not None:
                    self.metrics["persistent_negative_hit"]+=1
                    return retained
            result=self._check_once(plan,rows,files,pair,controls,output,directory,protected=protected,floors=floors)
            if result is not None and self.store is not None:self.store.put(binding,result)
            return result

        return self.cells.get(binding,produce)

    def _check_once(self, plan, rows, files, pair, controls, output, directory,
                    *, protected=(), floors=None):
        if not self.enabled or controls.get("allow_hard_cut") or controls.get("allow_unverified"):
            return None
        a, b = pair
        try:
            idx = plan["order"].index(a)
            edges = plan["edges"]
            e = edges[idx]
            if (e["from"], e["to"]) != pair or e.get("transition_policy") != "sync":
                return None
            locks = e.get("cue_locks") or {}
            if set(locks) != {"outgoing_end_seconds", "incoming_start_seconds"}:
                return None
            beats = e.get("overlap_beats")
            bars = e.get("overlap_bars")
            if type(beats) is int and 8 <= beats <= 256 and bars is None:
                count, beat_count, total_beats = beats/4, beats, beats
            elif bars == 1 and beats is None:
                count, beat_count, total_beats = 1, None, 4
            else:
                return None
            by = {r["id"]: r for r in rows}
            if any(by[i].get("timeline_edit") for i in pair):
                return None
            native_a, native_b = float(by[a]["bpm"]), float(by[b]["bpm"])
            if not all(math.isfinite(x) and x > 0 for x in (native_a, native_b)):
                return None
            if max(abs(native_b/native_a-1), abs(native_a/native_b-1)) > controls.get("sync_max_change", .4)+1e-6:
                return None  # original exact error/route stays authoritative
            trim = max(float(controls.get("max_intro_trim_seconds", 32.)),
                       max(float(r.get("duration", r.get("duration_seconds"))) for r in rows))
            rate = controls["sample_rate"]
            limit = controls.get("max_local_warp_change", .15)
            confidence = controls.get("minimum_grid_confidence", .75)
            sig = {i: record_key(by[i]) for i in pair}
            grid = {i: self._grid(by[i], sig[i], confidence) for i in pair}
            if not all(grid[i][0] or self.stock._local_validation_possible(by[i], grid[i]) for i in pair):
                return None
            # Same head-before-tail ordering as frozen shared-SYNC route.
            h = self._window(by[b], sig[b], grid[b], role="head",
                cue=locks["incoming_start_seconds"], count=count, beat_count=beat_count,
                rate=rate, trim=trim, limit=limit, confidence=confidence)
            if isinstance(h, Reject):
                return self._refused(h)
            t = self._window(by[a], sig[a], grid[a], role="tail",
                cue=locks["outgoing_end_seconds"], count=count, beat_count=beat_count,
                rate=rate, trim=trim, limit=limit, confidence=confidence)
            if isinstance(t, Reject):
                return self._refused(t)
            clock = self.clock.get(key(native_a, native_b, total_beats, rate),
                lambda: self.sync.shared_clock(native_a, native_b, total_beats, rate))
            h.clock = t.clock = deepcopy(clock)
            h.frames = t.frames = clock["frames"]
            self.metrics["pair_windows_possible"] += 1
            floors = floors or {}
            # Only sections the original recompute recalculates; never rebind
            # accepted/protected sections or their saved chapters.
            if a not in protected and e.get("finite_variant_id"):
                prev = self._neighbor(plan, by, files, edges[idx-1], controls,
                                      trim, output, directory) if idx else None
                if not idx or prev is not None:
                    result = self._deck(by[a], sig[a], plan["sections"][a],
                        prev[0] if prev else None, t, prev[2] if prev else 0,
                        clock["frames"], None, controls, floors.get(a, 179.95), role="tail")
                    if result is not None:
                        return self._refused(result)
            if b not in protected and e.get("finite_variant_id"):
                has_next = idx+1 < len(edges)
                nxt = self._neighbor(plan, by, files, edges[idx+1], controls,
                                     trim, output, directory) if has_next else None
                if not has_next or nxt is not None:
                    result = self._deck(by[b], sig[b], plan["sections"][b], h,
                        nxt[1] if nxt else None, clock["frames"], nxt[2] if nxt else 0,
                        nxt[4] if nxt and nxt[3] == "outgoing_only_vinyl" else None,
                        controls, floors.get(b, 179.95), role="head")
                    if result is not None:
                        return self._refused(result)
        except (KeyError, TypeError, ValueError, OverflowError):
            # Unknown/unsupported numeric or metadata path is never excluded.
            self.metrics["unknown"] += 1
        return None

    def _refused(self, result):
        self.metrics["reject_"+result.kind] += 1
        return result


def install(finite, geometry_base, renderer_factory, pacing, stock, sync, *, store=None):
    """Install in an isolated FUTURE dispatcher before starting a build.

    Caller must keep existing selected plan, consumed ranks and accepted audio;
    do not live-patch or restart solely to enable the optimization.  On any
    unsupported source revision this leaves all original functions unchanged.
    """
    root = Path(geometry_base.__file__).parent
    if (sha(geometry_base.__file__) != BASE_SHA or sha(finite.__file__) != FINITE_SHA
        or sha(root/"frozen_render.py") != FROZEN_SHA
        or sha(renderer_factory.__file__) != FACTORY_SHA
        or sha(pacing.__file__) != PACING_SHA
        or sha(root/"chapter_contract.py") != CHAPTER_SHA):
        return None
    matrix = CueMatrix(stock, sync, renderer_factory.preview, store=store)
    if not matrix.enabled:
        return None
    if getattr(finite.FiniteSearch, "_cue_matrix_installed", False):
        raise RuntimeError("CUE matrix already installed")
    original_run = pacing.run
    original_recompute = finite.FiniteSearch.recompute

    def run(search, function, *args, **kwargs):
        # candidate_pacing_memo.run receives the exact pair and variant used
        # by the stock candidate.  Source effect production runs outside scope.
        scope = None
        if len(args) == 8:
            pair, node = args[3], args[4]
            if isinstance(node, dict) and isinstance(pair, tuple) and len(pair) == 2:
                method = node.get("method", "")
                if not (method.startswith("loop_") or method in {"riff_support", "native_switch", "echo_bridge", "vinyl_exit"}):
                    scope = (search, pair)
        token = _scope.set(scope)
        try:
            return original_run(search, function, *args, **kwargs)
        finally:
            _scope.reset(token)

    def recompute(self, plan, rows, files, output, directory, controls):
        scope = _scope.get()
        if scope is not None and scope[0] is self:
            from chapter_contract import floor
            pair = scope[1]
            result = matrix.check(plan, rows, files, pair, controls, output, directory,
                                  protected=self.protected,
                                  floors={i: floor(self, i) for i in pair})
            if result is not None:
                proofs = getattr(self, "_candidate_nominal_proofs", None)
                if proofs is not None:
                    proofs[result.context_sha256] = result.proof()
                if result.kind == "exact_local_window":
                    from cue_window_refusal import CueWindowRefusal
                    raise CueWindowRefusal(result.reason, result.source_id, result.role,
                                           result.context_sha256)
                raise ValueError(result.reason)
        return original_recompute(self, plan, rows, files, output, directory, controls)

    pacing.run = run
    finite.FiniteSearch.recompute = recompute
    finite.FiniteSearch._cue_matrix_installed = True
    finite.FiniteSearch.cue_matrix = matrix
    return matrix
