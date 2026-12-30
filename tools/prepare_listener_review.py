"""Prepare local, unmarked stereo clips and two independently shuffled forms."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import secrets
import subprocess

import numpy as np
import soundfile as sf

from superdj import audio
from superdj.history import content_hash
from superdj.resource_limits import limit_scope
from superdj.storage_budget import WorkBudget, validate_storage_path, workstation_policy
from tools.listener_review import HEADER, MID, RATE, catalog, digest
from tools.replay_pulse_archive import _pcm_digest


def _window(case, audio):
    lo, stop, sha = case["crop"]
    if (lo < 0 or stop > len(audio) or lo >= stop
            or _pcm_digest(audio[lo:stop]) != sha):
        raise ValueError("Different source clock or decoded PCM")
    i = case["centre"]
    if not MID+720 <= i <= len(audio)-MID-720:
        raise ValueError("No complete listening window")
    return audio[i-MID-720:i+MID+720].copy()


def _load(bank, sources, ffmpeg):
    selected = {}
    for sha in sorted({v["source"] for v in bank}):
        f = Path(sources[sha])
        if not f.is_absolute() or not f.is_file() or content_hash(f) != sha:
            raise ValueError("Wrong audio recording for "+sha)
        cmd = audio._command(f, RATE, 2, ffmpeg)+["pipe:1"]
        pcm = np.frombuffer(subprocess.check_output(
            cmd, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)),
            dtype="<f4").reshape(-1, 2)
        for i, item in enumerate(bank):
            if item["source"] == sha:
                selected[i] = _window(item, pcm)
        del pcm
    return selected


def _safe(p):
    validate_storage_path(p)
    if p.resolve() != p or p.is_symlink():
        raise ValueError("Use a new private folder, without links")
    return p


def _make(bank, clips, folder):
    rng = secrets.SystemRandom()
    key = dict(schema="listener-panel-v1", catalog=digest(bank), maps={})
    starts = set()
    for side in ("A", "B"):
        directory = _safe(folder/side)
        directory.mkdir()
        items = list(range(len(bank)))
        rng.shuffle(items)
        mapping = key["maps"][side] = {}
        for i in items:
            first = rng.randrange(1441)
            while (i, first) in starts:
                first = rng.randrange(1441)
            starts.add((i, first))
            label = secrets.token_hex(8)
            start = bank[i]["centre"]-MID-720+first
            block = clips[i][first:first+2*MID]
            target = _safe(directory/(label+".wav"))
            with sf.SoundFile(target, "x", samplerate=RATE, channels=2,
                              format="WAV", subtype="FLOAT") as f:
                f.write(block)
            mapping[label] = [i, start, _pcm_digest(block)]
        with _safe(directory/"marks.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow(HEADER)
            writer.writerows([label, "", "", ""] for label in mapping)
    with _safe(folder/"index.json").open("x", encoding="utf-8") as handle:
        json.dump(key, handle, allow_nan=False)
    return key


PANEL = "cb1bd9f2c54e48335874428949cb8541ff3f01a6740427c05091dccab3ff9f65"


def fingerprints(bank):
    raw = Path(__file__).with_name("pulse-listener-crops-v1.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PANEL:
        raise ValueError("Different blind target file")
    data = json.loads(raw)
    if data["catalog"] != digest(bank) or len(data["centre_pcm"]) != len(bank):
        raise ValueError("Wrong listener sample binding")
    return data["centre_pcm"]


def verify(bank, key, folder, *, check_audio=True):
    if (key["schema"] != "listener-panel-v1" or key["catalog"] != digest(bank)
            or set(key["maps"]) != {"A", "B"}):
        raise ValueError("Different annotation panel")
    pinned = fingerprints(bank) if check_audio else None
    seen, offsets = set(), set()
    for side, entries in key["maps"].items():
        if sorted(row[0] for row in entries.values()) != list(range(len(bank))):
            raise ValueError("Missing or repeated source instant")
        for identifier, (i, start, expected) in entries.items():
            if (not re.fullmatch("[a-f0-9]{16}", identifier) or identifier in seen
                    or type(i) is not int or type(start) is not int
                    or abs(start+MID-bank[i]["centre"]) > 720
                    or (i, start) in offsets):
                raise ValueError("Invalid or repeated listener task")
            offsets.add((i, start))
            seen.add(identifier)
            if check_audio:
                audio_path = folder/side/(identifier+".wav")
                with sf.SoundFile(audio_path) as f:
                    if (f.format != "WAV" or f.subtype != "FLOAT" or f.channels != 2
                            or len(f) != 2*MID or f.samplerate != RATE):
                        raise ValueError("Different clip format")
                    stereo = f.read(dtype="float32")
                    k = bank[i]["centre"]-start
                    centre = _pcm_digest(stereo[k-RATE//2:k+RATE//2])
                    if centre != pinned[i] or _pcm_digest(stereo) != expected:
                        raise ValueError("Modified sample clock or listening clip")


def prepare(folder, sources, *, ffmpeg):
    directory = _safe(folder.absolute())
    if directory.exists():
        raise ValueError("Use a new directory, never overwrite listener notes")
    bank = catalog()
    config = workstation_policy()
    budget = WorkBudget(int(config["storage_max_gb"]*10**9), [Path(config["storage_root"])])
    remaining = len(bank)*2*(16*MID+4096)+250000
    budget.check(remaining)
    with limit_scope(native=True):
        clips = _load(bank, sources, ffmpeg)
    for i, sha in enumerate(fingerprints(bank)):
        k = MID+720
        if _pcm_digest(clips[i][k-RATE//2:k+RATE//2]) != sha:
            raise ValueError("Different local clock")
    budget.check(remaining)
    _safe(directory).mkdir(parents=True)
    key = _make(bank, clips, directory)
    verify(bank, key, directory)
    return dict(catalog=digest(bank), sources=len({v["source"] for v in bank}),
                items=len(bank), clips=2*len(bank), labelled=0)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--sources", type=Path, required=True)
    cli.add_argument("--ffmpeg", required=True)
    args = cli.parse_args(argv)
    sources = json.loads(args.sources.read_text("utf-8-sig"))
    print(json.dumps(prepare(args.folder, sources, ffmpeg=args.ffmpeg)))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
