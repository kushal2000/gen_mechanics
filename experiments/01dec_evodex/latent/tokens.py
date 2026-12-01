"""Design tokens for the EvoDex latent design search (1 Dec 2026; "Evolving Dexterous Robots from Scratch", arXiv 2609.33101,
B.3 adapted to our grammar v10). A design (hand_sampler/grammar/v3 dict) becomes a binned token sequence:

    BOS  ( NEWF Y Z FACING TILT ROLL  ( JOINT AZ EL LEN )x2..4 )x2..6  END

Y, Z     the finger's base on the plate, mm, 1 mm bins over [-115, 115] (designs are centred to whole mm)
FACING   0..345 deg, 15 deg bins          TILT 0..60 deg, 15 deg bins          ROLL -180..165 deg, 15 deg bins
AZ       the joint axis azimuth RELATIVE to the finger's roll, mod 360, 30 deg bins (flexion 0, abduction 90 / 270, skew else)
EL       the axis elevation, -90..90 deg, 30 deg bins (0 = in the link's cross-section; +-90 = a twist about the link)
LEN      the link length after the joint, 0..60 mm, 5 mm bins (0 = a co-located knuckle's first link)
Control tokens (as the paper's): NEWF starts a new finger (appendage), JOINT extends the current one, END ends the sequence.

Lossless up to the axis azimuth's multiple of 360 deg (az is written back as roll + AZ, wrapped to [-180, 180)); `canonical`
applies that same wrap so round-trip comparisons and de-duplication use one form.

GrammarMask: which tokens are legal next, from the grammar rules checkable token by token (verified on 143k fingers of the
v14 / v15 archives): 2-6 fingers; 2-4 joints; the last joint a flexion with AZ 0, EL 0; link 0 is 0 or 15-60 mm, later links
25-60 mm; a 0 mm first link is a knuckle: (abduction, flexion) with 2-4 joints or (flexion, abduction) with 3-4, both EL 0;
tilt > 0 only on a single-axis near-abduction base (AZ within 30 deg of 90 / 270, |EL| <= 30); a knuckle's 2nd joint within
30 deg (AZ and EL) of the complementary kind; EL +-90 (twist) only on the first joint. Everything else (clearance, finger
gap, outward rule, palm size) is v3.valid after decoding."""
from __future__ import annotations

import numpy as np

FIELDS = {
    "Y": list(range(-115, 116)), "Z": list(range(-115, 116)), "FACING": list(range(0, 360, 15)),
    "TILT": list(range(0, 61, 15)), "ROLL": list(range(-180, 180, 15)), "AZ": list(range(0, 360, 30)),
    "EL": list(range(-90, 91, 30)), "LEN": list(range(0, 61, 5)),
}
CONTROL = ["PAD", "BOS", "END", "NEWF", "JOINT"]        # PAD 0, BOS 1, END 2 = the reference code's PAD / BOS / EOS ids
VOCAB: list[tuple[str, int | None]] = [(c, None) for c in CONTROL] + [(f, v) for f, vs in FIELDS.items() for v in vs]
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, END, NEWF, JOINT = (TOK[(c, None)] for c in CONTROL)
EOS = END
FIELD_OF = np.array([CONTROL.index(f) if v is None else -1 for f, v in VOCAB])        # control index or -1
FIELD_IDS = {f: np.array([TOK[(f, v)] for v in vs]) for f, vs in FIELDS.items()}
VALUE_OF = {i: v for i, (f, v) in enumerate(VOCAB)}
NAME_OF = {i: f for i, (f, v) in enumerate(VOCAB)}
V = len(VOCAB)
MAX_FINGERS, MIN_FINGERS, MAX_JOINTS, MIN_JOINTS = 6, 2, 4, 2
MAX_LEN = 1 + MAX_FINGERS * (6 + MAX_JOINTS * 4) + 1          # 134


def _wrap180(a: int) -> int:
    return ((int(a) + 180) % 360) - 180


def _snap(f: str, v: int) -> int:
    vs = FIELDS[f]
    return min(vs, key=lambda x: abs(x - v))


def canonical(design: dict) -> dict:
    """the design with every axis azimuth wrapped to [-180, 180) (the form `decode` writes)"""
    out = {k: v for k, v in design.items() if k != "fingers"}
    out["fingers"] = []
    for f in design["fingers"]:
        g = dict(f); g["joints"] = [{**j, "axis": [_wrap180(j["axis"][0]), int(j["axis"][1])]} for j in f["joints"]]
        out["fingers"].append(g)
    return out


def encode(design: dict, clip: bool = False) -> list[int]:
    """design dict -> token ids. clip: snap out-of-range / off-grid values (augmented designs); else they raise."""
    def t(f, v):
        v = int(v)
        if (f, v) not in TOK:
            if not clip:
                raise ValueError(f"{f}={v} is off the token grid")
            v = _snap(f, v)
        return TOK[(f, v)]
    ids = [BOS]
    for fd in design["fingers"][:MAX_FINGERS]:
        ids += [NEWF, t("Y", fd["y"]), t("Z", fd["z"]), t("FACING", fd["facing"] % 360), t("TILT", fd["tilt"]), t("ROLL", fd["roll"])]
        for j in fd["joints"][:MAX_JOINTS]:
            ids += [JOINT, t("AZ", (int(j["axis"][0]) - int(fd["roll"])) % 360), t("EL", j["axis"][1]), t("LEN", j["length"])]
    return ids + [END]


def decode(ids) -> dict:
    """token ids -> design dict (raises ValueError on a malformed sequence)"""
    ids = [int(i) for i in ids]
    if not ids or ids[0] != BOS:
        raise ValueError("no BOS")
    fingers, k = [], 1
    while k < len(ids):
        t = ids[k]
        if t == END:
            break
        if t != NEWF:
            raise ValueError(f"expected NEWF at {k}, got {VOCAB[t]}")
        vals = []
        for off, f in enumerate(("Y", "Z", "FACING", "TILT", "ROLL")):
            tt = ids[k + 1 + off]
            if NAME_OF[tt] != f:
                raise ValueError(f"expected {f} at {k + 1 + off}, got {VOCAB[tt]}")
            vals.append(VALUE_OF[tt])
        y, z, fa, ti, ro = vals; k += 6
        joints = []
        while k < len(ids) and ids[k] == JOINT:
            az, el, ln = (VALUE_OF[ids[k + 1 + o]] for o in range(3))
            if (NAME_OF[ids[k + 1]], NAME_OF[ids[k + 2]], NAME_OF[ids[k + 3]]) != ("AZ", "EL", "LEN"):
                raise ValueError(f"bad joint at {k}")
            joints.append({"type": "hinge", "axis": [_wrap180(ro + az), int(el)], "length": int(ln)})
            k += 4
        fingers.append({"y": int(y), "z": int(z), "facing": int(fa), "tilt": int(ti), "joints": joints, "roll": int(ro)})
    else:
        raise ValueError("no END")
    return {"grammar": "hand_grammar/2.0", "fingers": fingers, "palm_joints": []}


def pad(ids: list[int], n: int = MAX_LEN) -> np.ndarray:
    a = np.full(n, PAD, dtype=np.int16); a[:len(ids)] = ids[:n]; return a


class GrammarMask:
    """Incremental legality of the next token. step(tok) advances; allowed() -> bool[V]. Mirrors encode's layout."""
    _FINGER_FIELDS = ("Y", "Z", "FACING", "TILT", "ROLL")

    def legal_mask(self) -> np.ndarray:                                    # the reference HandGrammar's name
        return self.allowed()

    def __init__(self):
        self.seq = []; self.nf = 0; self.phase = "start"; self.fi = 0     # fi: index into finger fields / joint fields
        self.tilt = 0; self.joints = []; self.cur = {}

    def _can_close(self) -> bool:
        j = self.joints
        if len(j) < MIN_JOINTS:
            return False
        last = j[-1]
        if not (last["az"] == 0 and last["el"] == 0):
            return False
        if j[0]["len"] == 0 and j[0]["az"] == 0 and len(j) < 3:            # flexion-then-abduction knuckle: >= 3 joints
            return False
        return True

    def allowed(self) -> np.ndarray:
        m = np.zeros(V, dtype=bool)
        if self.phase == "start":
            m[BOS] = True
        elif self.phase == "between":                                      # after BOS or a finished finger
            if self.nf < MAX_FINGERS:
                m[NEWF] = True
            if self.nf >= MIN_FINGERS:
                m[END] = True
        elif self.phase == "finger":
            f = self._FINGER_FIELDS[self.fi]; m[FIELD_IDS[f]] = True
        elif self.phase == "after_finger":                                 # need a joint, or may close
            n = len(self.joints)
            if n < MAX_JOINTS:
                m[JOINT] = True
            if self._can_close():
                if self.nf < MAX_FINGERS:
                    m[NEWF] = True
                if self.nf >= MIN_FINGERS:
                    m[END] = True
        elif self.phase == "joint":
            n = len(self.joints)                                           # index of the joint being written
            f = ("AZ", "EL", "LEN")[self.fi]
            allow = set(FIELDS[f])
            j0 = self.joints[0] if self.joints else None
            knuckle = j0 is not None and j0["len"] == 0
            if f == "AZ":
                if n == MAX_JOINTS - 1:                                    # the 4th joint must be the last: a flexion
                    allow = {0}
                elif n == 0 and self.tilt > 0:                             # a tilted base: near-abduction (+-30 deg)
                    allow = {60, 90, 120, 240, 270, 300}
                elif n == 1 and knuckle:                                   # a knuckle's 2nd joint: near the other kind
                    allow = {60, 90, 120} if j0["az"] == 0 else {330, 0, 30}
                else:
                    allow = set(FIELDS["AZ"])
            elif f == "EL":
                if n == MAX_JOINTS - 1:
                    allow = {0}
                elif (n == 1 and knuckle) or (n == 0 and self.tilt > 0):
                    allow = {-30, 0, 30}
                elif n == 0:
                    allow = {-60, -30, 0, 30, 60, 90}
                else:
                    allow = {-60, -30, 0, 30, 60}
            else:                                                          # LEN
                if n == 0:
                    allow = {0} | set(range(15, 61, 5))
                    if self.tilt > 0 or not (self.cur["el"] == 0 and self.cur["az"] in (0, 90)):
                        allow.discard(0)                                   # a knuckle's 1st joint: exactly flexion / abduction
                else:
                    allow = set(range(25, 61, 5))
            m[[TOK[(f, v)] for v in sorted(allow)]] = True
        return m

    def step(self, t: int) -> None:
        if not self.allowed()[t]:
            raise ValueError(f"illegal token {VOCAB[t]} in phase {self.phase}")
        self.seq.append(t)
        if self.phase == "start":
            self.phase = "between"
        elif t == END:
            self.phase = "done"
        elif t == NEWF:
            self.nf += 1; self.phase = "finger"; self.fi = 0; self.joints = []; self.tilt = 0
        elif t == JOINT:
            self.phase = "joint"; self.fi = 0; self.cur = {}
        elif self.phase == "finger":
            if self._FINGER_FIELDS[self.fi] == "TILT":
                self.tilt = VALUE_OF[t]
            self.fi += 1
            if self.fi == len(self._FINGER_FIELDS):
                self.phase = "after_finger"
        elif self.phase == "joint":
            self.cur[("az", "el", "len")[self.fi]] = VALUE_OF[t]; self.fi += 1
            if self.fi == 3:
                self.joints.append(self.cur); self.phase = "after_finger"

    @property
    def done(self) -> bool:
        return self.phase == "done"


def legal(ids) -> bool:
    m = GrammarMask()
    try:
        for t in ids:
            m.step(int(t))
            if m.done:
                return True
    except ValueError:
        return False
    return False


__all__ = ["encode", "decode", "canonical", "pad", "GrammarMask", "legal", "V", "MAX_LEN", "PAD", "BOS", "NEWF", "JOINT", "END", "EOS",
           "FIELDS", "VOCAB", "TOK"]
