#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""BG/BB second-maximum check. Measures; changes no repository source.

RULES, FIXED BEFORE THE RUN
  1. A base counts as having a second, higher maximum when the independent multi-start finds a log likelihood
     above the crate's by MORE THAN 1e-8 absolute, AND at least one forecast differs by MORE THAN 1e-4 relative
     between the two parameter sets. Forecasts: probability alive at the next opportunity and expected purchases
     over 1, 5, 10 and 52 opportunities, for every distinct history in the base, using the crate's own forecast
     functions (bgbb::predict) at both parameter sets.
  2. A maximum that runs off to the edge (a parameter growing without limit, or the search ending at the box of
     the crate's parameters) gets its own column and is not counted as a second maximum.

OPERATIONAL DEFINITIONS (added before running; they do not change rules 1 and 2)
  * Both log likelihoods in rule 1 are evaluated with the crate's own likelihood (sum of count * log_likelihood).
  * Edge: any log-parameter within 1e-3 of the crate's box (+-12 in log space), or any parameter above 1e4 or
    below 1e-4 at the end of a start (one decade outside the start grid 1e-3..1e3).
  * Relative forecast difference = |f1 - f2| / max(|f1|, |f2|).
  * Extra, not counted: "flat ridge" = gap <= 1e-8 but forecasts differ > 1e-4. For each base, a local polish from
    the crate's own point tells a second maximum from a crate fit that stopped short.

DESIGN
  Unweighted: every customer is one History with weight 1. Master seed 20261120. 64 starts per base (scrambled
  Sobol in log space, 1e-3..1e3), L-BFGS-B with analytic gradient, then BFGS polish of the best interior ends.
  Process cap: main + Pool(W), W from BGBB_MAXIMA_WORKERS (default 2); the order of the results does not depend
  on W. Rust phases run alone. BLAS threads = 1.
Stages: gen | check | fit | ms | eval | report
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, subprocess, math, stat
import tempfile
import numpy as np
from scipy.special import betaln, digamma, logsumexp
from scipy.optimize import minimize, brentq
from scipy.stats import qmc

MASTER_SEED = 20261120
HERE = os.path.dirname(os.path.abspath(__file__))


def _directory_chain(path):
    """Return absolute directories from the filesystem root through path."""
    path = os.path.abspath(path)
    out = []
    while True:
        out.append(path)
        parent = os.path.dirname(path)
        if parent == path:
            return list(reversed(out))
        path = parent


def _trusted_system_symlink(parent_st, link_st):
    """Allow only root-owned symlinks inside root-owned non-world-writable directories (e.g. macOS /tmp, /var)."""
    return (
        stat.S_ISDIR(parent_st.st_mode)
        and parent_st.st_uid == 0
        and (stat.S_IMODE(parent_st.st_mode) & 0o022) == 0
        and link_st.st_uid == 0
    )


def _canonical_workspace_root(path):
    """Validate unresolved parent symlinks, then resolve trusted aliases while preserving the final component."""
    if "\0" in path or "\n" in path or "\r" in path:
        raise RuntimeError("workspace path contains control or newline characters")
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    chain = _directory_chain(parent)
    prev_st = None
    for component in chain:
        try:
            st = os.lstat(component)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            if prev_st is None or not _trusted_system_symlink(prev_st, st):
                raise RuntimeError(f"unsafe workspace ancestor is a symbolic link: {component}")
            prev_st = os.stat(component)
        else:
            prev_st = st
    return os.path.join(os.path.realpath(parent), os.path.basename(path))


# Output folder: BGBB_MAXIMA_OUT, or an owner-private folder in the system's temporary directory. Nothing is
# written into the tree. The uid keeps legitimate runs by different local accounts separate; ownership and mode
# checks below remain the security boundary because another account can still predict and pre-create the name.
_UID = os.getuid() if hasattr(os, "getuid") else None
ROOT = _canonical_workspace_root(os.environ.get("BGBB_MAXIMA_OUT") or
                                 os.path.join(tempfile.gettempdir(), f"bgbb_local_maxima-{_UID}"))
DATA = f"{ROOT}/data"


def _current_uid():
    if not hasattr(os, "getuid"):
        raise RuntimeError("the BG/BB study requires POSIX ownership checks")
    return os.getuid()


def _check_ancestor(path, st, uid):
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"unsafe workspace ancestor is not a real directory: {path}")
    if st.st_uid not in (0, uid):
        raise RuntimeError(f"unsafe workspace ancestor is owned by another account: {path}")
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o022 and not (mode & stat.S_ISVTX and st.st_uid in (0, uid)):
        raise RuntimeError(f"unsafe workspace ancestor is writable by another account: {path}")


def _check_workspace_root(path, st, uid):
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"workspace root is not a real directory: {path}")
    if st.st_uid != uid:
        raise RuntimeError(f"workspace root is owned by another account: {path}")
    if stat.S_IMODE(st.st_mode) & 0o022:
        raise RuntimeError(f"workspace root is writable by another account: {path}")


def _prepare_workspace_root(path):
    """Create path atomically as the current user, or validate and privatise an existing path."""
    path = _canonical_workspace_root(path)
    uid = _current_uid()

    # Check an existing final entry before its ancestors so a pre-created cross-account root is refused directly.
    try:
        existing = os.lstat(path)
    except FileNotFoundError:
        existing = None
    if existing is not None:
        _check_workspace_root(path, existing, uid)

    chain = _directory_chain(path)
    for directory in chain[:-1]:
        try:
            st = os.lstat(directory)
        except FileNotFoundError:
            try:
                os.mkdir(directory, 0o700)
            except FileExistsError:
                pass
            st = os.lstat(directory)
        _check_ancestor(directory, st, uid)

    if existing is None:
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass

    # Open with O_NOFOLLOW | O_DIRECTORY so fstat/fchmod operate on the validated directory fd itself.
    open_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, open_flags)
    except OSError as err:
        st = os.lstat(path)
        _check_workspace_root(path, st, uid)
        raise RuntimeError(f"workspace root could not be opened safely: {path}") from err
    try:
        st = os.fstat(fd)
        _check_workspace_root(path, st, uid)
        os.fchmod(fd, 0o700)
        st = os.fstat(fd)
        if stat.S_IMODE(st.st_mode) != 0o700:
            raise RuntimeError(f"workspace root could not be made owner-private: {path}")
    finally:
        os.close(fd)
    for directory in chain[:-1]:
        _check_ancestor(directory, os.lstat(directory), uid)
    return path


def _check_workspace_entry(path, st, uid, expect_directory=None):
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"workspace contains a symbolic link: {path}")
    if st.st_uid != uid:
        raise RuntimeError(f"workspace entry is owned by another account: {path}")
    if stat.S_IMODE(st.st_mode) & 0o022:
        raise RuntimeError(f"workspace entry is writable by another account: {path}")
    if stat.S_ISDIR(st.st_mode):
        if expect_directory is False:
            raise RuntimeError(f"workspace file is a directory: {path}")
    elif stat.S_ISREG(st.st_mode):
        if expect_directory is True:
            raise RuntimeError(f"workspace directory is a file: {path}")
        if st.st_nlink != 1:
            raise RuntimeError(f"workspace file has multiple hard links: {path}")
    else:
        raise RuntimeError(f"workspace contains a non-file entry: {path}")


def _validate_workspace_tree(path):
    """Reject pre-placed links and foreign or writable entries before using persistent study data."""
    if not os.path.lexists(path):
        return
    uid = _current_uid()
    st = os.lstat(path)
    _check_workspace_entry(path, st, uid)
    if stat.S_ISDIR(st.st_mode):
        with os.scandir(path) as entries:
            for entry in entries:
                _validate_workspace_tree(entry.path)


def _prepare_workspace(path=None):
    if path is None:
        path = ROOT
    path = _prepare_workspace_root(path)
    os.umask(0o077)
    _validate_workspace_tree(os.path.join(path, "data"))
    for name in ("results.csv", "table.md", "edge.md"):
        _validate_workspace_tree(os.path.join(path, name))


def _workspace_relative(path):
    path = os.path.abspath(path)
    if os.path.commonpath((ROOT, path)) != ROOT:
        raise RuntimeError(f"path escapes the private workspace: {path}")
    return os.path.relpath(path, ROOT)


def _private_makedirs(path):
    """Create directories beneath the prepared workspace without accepting links or foreign entries."""
    relative = _workspace_relative(path)
    current = ROOT
    uid = _current_uid()
    for part in relative.split(os.sep):
        if part == ".":
            continue
        current = os.path.join(current, part)
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            os.mkdir(current, 0o700)
            os.chmod(current, 0o700)
            st = os.lstat(current)
        _check_workspace_entry(current, st, uid, expect_directory=True)


def _validate_workspace_file(path, must_exist):
    """Validate every existing component and require a regular, unlinked final file when present."""
    relative = _workspace_relative(path)
    current = ROOT
    uid = _current_uid()
    parts = relative.split(os.sep)
    for i, part in enumerate(parts):
        current = os.path.join(current, part)
        final = i == len(parts) - 1
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            if final and not must_exist:
                return
            raise RuntimeError(f"workspace path does not exist: {current}") from None
        _check_workspace_entry(current, st, uid, expect_directory=False if final else True)


def _check_recorder(path):
    st = os.lstat(path)
    _check_workspace_entry(path, st, _current_uid(), expect_directory=False)
    if not stat.S_IMODE(st.st_mode) & stat.S_IXUSR:
        raise RuntimeError(f"freshly built recorder is not executable: {path}")


def _verify_built_recorder(path, target):
    uid = _current_uid()
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"built recorder is not a regular file: {path}")
    if st.st_uid != uid or (stat.S_IMODE(st.st_mode) & 0o022):
        raise RuntimeError(f"built recorder has unsafe ownership or permissions: {path}")
    if not (stat.S_IMODE(st.st_mode) & stat.S_IXUSR):
        raise RuntimeError(f"freshly built recorder is not executable: {path}")
    if st.st_nlink == 1:
        return st
    if st.st_nlink != 2:
        raise RuntimeError(f"workspace file has multiple hard links: {path}")
    # On Linux Cargo hard-links the release binary to target/release/deps/bgbb_maxima-*
    # or target/release/build/bgbb_maxima/*/out/bgbb_maxima depending on Cargo layout.
    release_dir = os.path.join(target, "release")
    matches = []
    pending = [release_dir]
    while pending:
        current = pending.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                est = os.lstat(entry.path)
                if stat.S_ISLNK(est.st_mode) or est.st_uid != uid or (stat.S_IMODE(est.st_mode) & 0o022):
                    raise RuntimeError(f"unsafe entry in private build target: {entry.path}")
                if stat.S_ISDIR(est.st_mode):
                    pending.append(entry.path)
                elif stat.S_ISREG(est.st_mode) and (est.st_dev, est.st_ino) == (st.st_dev, st.st_ino):
                    matches.append(entry.path)
    if len(matches) != 2:
        raise RuntimeError(f"workspace file has external hard links: {path}")
    return st


def build(target):
    """Build the recorder in recorder/ against the crate source three levels up, into target."""
    env = dict(os.environ, CARGO_TARGET_DIR=target)
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--manifest-path", os.path.join(HERE, "recorder", "Cargo.toml")],
        check=True, env=env, cwd=HERE,
    )
    built = os.path.join(target, "release", "bgbb_maxima")
    st = _verify_built_recorder(built, target)
    recorder = os.path.join(target, "bgbb_maxima_exec")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    src_fd = os.open(built, os.O_RDONLY | nofollow)
    try:
        fst = os.fstat(src_fd)
        if (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
            raise RuntimeError(f"built recorder changed before copy: {built}")
        dst_fd = os.open(recorder, os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow, 0o700)
        try:
            os.fchmod(dst_fd, 0o700)
            while True:
                chunk = os.read(src_fd, 1 << 16)
                if not chunk:
                    break
                os.write(dst_fd, chunk)
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)
    _check_recorder(recorder)
    return recorder


N_STARTS = 64
BOX = 12.0
EDGE_BOX = BOX - 1e-3
EDGE_RUN = math.log(1e4)
GAP_TOL = 1e-8
FC_TOL = 1e-4


# ---------- likelihood from the module documentation (Fader, Hardie, Shang 2010) ----------
def term_matrix(n, tx, x):
    """Index arrays of the log-beta terms: column 0 = stays active, columns 1.. = dropout after opportunity i."""
    n, tx, x = (np.asarray(v, dtype=float) for v in (n, tx, x))
    nmax = int((n - tx).max())
    j = np.arange(nmax)[None, :]
    i = tx[:, None] + j
    valid = j < (n - tx)[:, None]
    m = np.concatenate([(n - x)[:, None], np.where(valid, i - x[:, None], 0.0)], axis=1)  # second beta shape offset
    r = np.concatenate([n[:, None], np.where(valid, i, 0.0)], axis=1)                       # delta offset
    s = np.concatenate([np.zeros((len(n), 1)), np.ones((len(n), nmax))], axis=1)            # gamma offset
    ok = np.concatenate([np.ones((len(n), 1), bool), valid], axis=1)
    return m, r, s, ok, x[:, None]


def loglik_patterns(p, tm):
    a, b, g, d = p
    m, r, s, ok, x = tm
    lt = betaln(a + x, b + m) - betaln(a, b) + betaln(g + s, d + r) - betaln(g, d)
    lt = np.where(ok, lt, -np.inf)
    return logsumexp(lt, axis=1)


def objective(z, tm, cnt, N):
    """Mean negative log likelihood and its gradient in log parameters."""
    a, b, g, d = np.exp(z)
    m, r, s, ok, x = tm
    lt = betaln(a + x, b + m) - betaln(a, b) + betaln(g + s, d + r) - betaln(g, d)
    lt = np.where(ok, lt, -np.inf)
    L = logsumexp(lt, axis=1)
    w = np.exp(lt - L[:, None])  # softmax over paths, zero where invalid
    pa, pb = a + x, b + m
    pg, pd = g + s, d + r
    dg = digamma(a + b), digamma(g + d)
    t1 = digamma(pa + pb)
    t2 = digamma(pg + pd)
    da = (digamma(pa) - t1) - (digamma(a) - dg[0])
    db = (digamma(pb) - t1) - (digamma(b) - dg[0])
    dga = (digamma(pg) - t2) - (digamma(g) - dg[1])
    dd = (digamma(pd) - t2) - (digamma(d) - dg[1])
    grad = np.array([(w * da).sum(1) @ cnt, (w * db).sum(1) @ cnt, (w * dga).sum(1) @ cnt, (w * dd).sum(1) @ cnt])
    grad = grad * np.exp(z)
    return -(L @ cnt) / N, -grad / N


# ---------- data generation ----------
def simulate(rng, params, n, N):
    a, b, g, d = params
    p = rng.beta(a, b, N)
    q = rng.beta(g, d, N)
    alive = np.ones(N, bool)
    x = np.zeros(N, int)
    tx = np.zeros(N, int)
    for t in range(1, n + 1):
        alive &= ~(rng.random(N) < q)  # dropout decision before each opportunity
        buy = alive & (rng.random(N) < p)
        x += buy
        tx = np.where(buy, t, tx)
    return x, tx


def pattern_counts(cohorts):
    out = {}
    for n, x, tx in cohorts:
        for xi, ti in zip(x, tx):
            k = (n, int(ti), int(xi))
            out[k] = out.get(k, 0) + 1
    return out


def p_nonbuyer(params, n):
    return math.exp(float(loglik_patterns(params, term_matrix([n], [0], [0]))[0]))


def logu(rng, lo, hi, size=None):
    return np.exp(rng.uniform(math.log(lo), math.log(hi), size))


def make_bases():
    bases = []
    ss = np.random.SeedSequence(MASTER_SEED)
    kids = ss.spawn(8)
    # (a) 88 ordinary: Sobol over alpha,beta,gamma,delta in 0.3..10 (log scale)
    sob = qmc.Sobol(d=4, scramble=True, seed=np.random.default_rng(kids[0])).random(88)
    rng = np.random.default_rng(kids[1])
    for i, u in enumerate(sob):
        par = tuple(np.exp(math.log(0.3) + u * (math.log(10) - math.log(0.3))))
        n = int(rng.integers(6, 13))
        N = int(round(logu(rng, 500, 5000)))
        cohorts = [(n, N)] if i % 2 == 0 else [(n, N // 3), (n - 1, N // 3), (n - 2, N - 2 * (N // 3))]
        bases.append(dict(id=f"a{i:03d}", group="a", params=par, cohorts=cohorts))
    # (b) non-buyers: 12 bases each at 40, 60, 80 percent of the cohort never bought
    rng = np.random.default_rng(kids[2])
    for share in (0.4, 0.6, 0.8):
        k = 0
        while k < 12:
            a, g, d = logu(rng, 0.3, 10, 3)
            n = int(rng.integers(6, 13))
            N = int(round(logu(rng, 500, 5000)))
            f = lambda lb: p_nonbuyer((a, math.exp(lb), g, d), n) - share
            lo, hi = math.log(1e-3), math.log(1e4)
            if f(lo) * f(hi) > 0:
                continue
            b = math.exp(brentq(f, lo, hi, xtol=1e-12))
            if not (0.05 <= b <= 1000):
                continue
            bases.append(dict(id=f"b{int(share*100)}_{k:02d}", group="b", params=(a, b, g, d), cohorts=[(n, N)], target_share=share))
            k += 1
    # (c) small cohorts: 50..200 customers
    sob = qmc.Sobol(d=4, scramble=True, seed=np.random.default_rng(kids[3])).random(36)
    rng = np.random.default_rng(kids[4])
    for i, u in enumerate(sob):
        par = tuple(np.exp(math.log(0.3) + u * (math.log(10) - math.log(0.3))))
        bases.append(dict(id=f"c{i:03d}", group="c", params=par, cohorts=[(int(rng.integers(6, 13)), int(rng.integers(50, 201)))]))
    # (d) short histories: 3..6 opportunities
    sob = qmc.Sobol(d=4, scramble=True, seed=np.random.default_rng(kids[5])).random(36)
    rng = np.random.default_rng(kids[6])
    for i, u in enumerate(sob):
        par = tuple(np.exp(math.log(0.3) + u * (math.log(10) - math.log(0.3))))
        bases.append(dict(id=f"d{i:03d}", group="d", params=par, cohorts=[(int(rng.integers(3, 7)), int(round(logu(rng, 500, 5000))))]))
    return bases, kids[7]


def stage_gen():
    _private_makedirs(f"{DATA}/bases")
    bases, sim_ss = make_bases()
    meta = []
    for i, bs in enumerate(bases):
        rng = np.random.default_rng(sim_ss.spawn(len(bases))[i] if False else np.random.SeedSequence(MASTER_SEED, spawn_key=(99, i)))
        cohorts = []
        for n, N in bs["cohorts"]:
            x, tx = simulate(rng, bs["params"], n, N)
            cohorts.append((n, x, tx))
        pc = pattern_counts(cohorts)
        with open(f"{DATA}/bases/{bs['id']}.txt", "w") as fh:
            for (n, tx, x), c in sorted(pc.items()):
                fh.write(f"{n} {tx} {x} {c}\n")
        tot = sum(pc.values())
        nb = sum(c for (n, tx, x), c in pc.items() if x == 0) / tot
        bs = dict(bs, params=[float(v) for v in bs["params"]], n_customers=tot, distinct=len(pc), nonbuyer_share=nb)
        meta.append(bs)
    json.dump(meta, open(f"{DATA}/bases.json", "w"), indent=1)
    with open(f"{DATA}/fit_list.txt", "w") as fh:
        for bs in meta:
            fh.write(f"{bs['id']} {DATA}/bases/{bs['id']}.txt\n")
    from collections import Counter
    print(Counter(b["group"] for b in meta), "bases written;",
          "non-buyer shares of group b:", {t: round(float(np.mean([b['nonbuyer_share'] for b in meta if b['group']=='b' and b['target_share']==t])), 3) for t in (0.4, 0.6, 0.8)})


def rust(mode, inp, outp):
    _validate_workspace_file(inp, must_exist=True)
    _validate_workspace_file(outp, must_exist=False)
    # A new owner-private target makes pathname existence irrelevant: every execution uses the recorder just built
    # from the checked-in manifest and source, never a binary retained in the persistent workspace.
    with tempfile.TemporaryDirectory(prefix="bgbb-maxima-target-", dir=ROOT) as target:
        recorder = build(target)
        subprocess.run([recorder, mode, inp, outp], check=True)


def load_base(bid):
    rows = np.loadtxt(f"{DATA}/bases/{bid}.txt", dtype=int, ndmin=2)
    return rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3].astype(float)


def stage_check():
    rng = np.random.default_rng(MASTER_SEED + 1)
    lines, pyv = [], []
    for _ in range(40):
        p = tuple(logu(rng, 0.05, 50, 4))
        n = int(rng.integers(1, 15))
        tx = int(rng.integers(0, n + 1))
        x = 0 if tx == 0 else int(rng.integers(1, tx + 1))
        lines.append(" ".join(repr(float(v)) for v in (*p, n, tx, x)))
        pyv.append(float(loglik_patterns(p, term_matrix([n], [tx], [x]))[0]))
    open(f"{DATA}/check_in.txt", "w").write("\n".join(lines) + "\n")
    rust("ll", f"{DATA}/check_in.txt", f"{DATA}/check_out.txt")
    rv = [float(t) for t in open(f"{DATA}/check_out.txt").read().split()]
    worst = max(abs(a - b) / max(abs(b), 1e-300) for a, b in zip(pyv, rv))
    print(f"loglik check: {len(rv)} points, worst relative difference Python vs crate = {worst:.3e}")
    # gradient check against central differences
    bid = "a000"
    n, tx, x, c = load_base(bid)
    tm = term_matrix(n, tx, x)
    z = np.log([1.3, 2.1, 0.8, 3.0])
    f0, g0 = objective(z, tm, c, c.sum())
    gfd = np.array([(objective(z + e, tm, c, c.sum())[0] - objective(z - e, tm, c, c.sum())[0]) / 2e-6 for e in np.eye(4) * 1e-6])
    print("gradient check: max abs diff to central differences =", np.abs(gfd - g0).max())
    if not worst < 1e-10:
        raise RuntimeError(f"likelihood mismatch: worst relative difference {worst:.3e}")


def stage_fit():
    t0 = __import__("time").time()
    rust("fit", f"{DATA}/fit_list.txt", f"{DATA}/crate_fit.txt")
    print("crate fit phase seconds:", round(__import__("time").time() - t0, 1))


def read_crate_fits():
    out = {}
    for ln in open(f"{DATA}/crate_fit.txt"):
        t = ln.split()
        if t[1] == "ERR":
            out[t[0]] = dict(err=" ".join(t[2:]))
        else:
            out[t[0]] = dict(converged=bool(int(t[1])), at_bound=bool(int(t[2])), ll=float(t[3]),
                             params=[float(v) for v in t[4:8]], distinct=int(t[8]), secs=float(t[9]))
    return out


# ---------- multi-start ----------
def is_edge(z):
    return bool(np.max(np.abs(z)) >= EDGE_RUN or np.max(np.abs(z)) >= EDGE_BOX)


def run_one(args):
    bid, crate_params = args
    n, tx, x, c = load_base(bid)
    tm = term_matrix(n, tx, x)
    N = c.sum()
    fun = lambda z: objective(z, tm, c, N)
    bounds = [(-BOX, BOX)] * 4
    k = [i for i, b in enumerate(json.load(open(f"{DATA}/bases.json"))) if b["id"] == bid][0]
    sob = qmc.Sobol(d=4, scramble=True, seed=np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(7, k)))).random_base2(6)
    starts = math.log(1e-3) + sob * (math.log(1e3) - math.log(1e-3))
    ends = []
    for z0 in starts:
        try:
            r = minimize(fun, z0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=3000, maxfun=20000, ftol=1e-15, gtol=1e-11))
            if np.isfinite(r.fun):
                ends.append((float(r.fun), r.x))
        except Exception:
            pass

    def polish(z0):
        try:
            r = minimize(fun, z0, jac=True, method="BFGS", options=dict(gtol=1e-12, maxiter=500))
            if np.isfinite(r.fun) and r.fun <= fun(z0)[0] + 1e-15 and np.max(np.abs(r.x)) < BOX:
                return float(r.fun), r.x
        except Exception:
            pass
        return float(fun(z0)[0]), np.asarray(z0)

    inter = sorted([e for e in ends if not is_edge(e[1])], key=lambda e: e[0])
    edge = sorted([e for e in ends if is_edge(e[1])], key=lambda e: e[0])
    top = [polish(z) for _, z in inter[:5]]
    top.sort(key=lambda e: e[0])
    # distinct interior maxima: cluster by mean-nll within 1e-9 relative
    clusters = []
    for f, z in sorted(inter, key=lambda e: e[0]):
        if not clusters or abs(f - clusters[-1][0]) > 1e-9 * max(1, abs(f)) or np.max(np.abs(z - clusters[-1][1])) > 1e-3:
            clusters.append((f, z))
    res = dict(id=bid, n_ends=len(ends), n_interior=len(inter), n_edge=len(edge), n_clusters=len(clusters),
               best_interior=None, best_edge=None, polish_crate=None,
               cluster_ll=[-float(f) * N for f, _ in clusters[:6]])
    if top:
        res["best_interior"] = dict(ll_mine=-top[0][0] * N, params=list(np.exp(top[0][1])))
    if edge:
        res["best_edge"] = dict(ll_mine=-edge[0][0] * N, params=list(np.exp(edge[0][1])))
    if crate_params is not None:
        zc = np.clip(np.log(crate_params), -BOX + 1e-9, BOX - 1e-9)
        f, z = polish(zc)
        res["polish_crate"] = dict(ll_mine=-f * N, params=list(np.exp(z)))
    return res


def stage_ms():
    from multiprocessing import Pool
    fits = read_crate_fits()
    meta = json.load(open(f"{DATA}/bases.json"))
    jobs = [(b["id"], fits[b["id"]].get("params")) for b in meta]
    out = {}
    t0 = __import__("time").time()
    with Pool(int(os.environ.get("BGBB_MAXIMA_WORKERS", "2"))) as pool:
        for i, r in enumerate(pool.imap(run_one, jobs, chunksize=1)):
            out[r["id"]] = r
            if i % 10 == 0:
                print(i, r["id"], round(__import__("time").time() - t0), "s", flush=True)
                json.dump(out, open(f"{DATA}/ms_partial.json", "w"))
    json.dump(out, open(f"{DATA}/ms.json", "w"), indent=1)
    print("multi-start done in", round(__import__("time").time() - t0), "s")


# ---------- forecasts at both parameter sets, by the crate ----------
def stage_eval():
    fits = read_crate_fits()
    ms = json.load(open(f"{DATA}/ms.json"))
    meta = json.load(open(f"{DATA}/bases.json"))
    chunks, order = [], []
    for b in meta:
        bid = b["id"]
        f = fits[bid]
        if "err" in f:
            continue
        rows = open(f"{DATA}/bases/{bid}.txt").read().strip().splitlines()
        for tag, key in (("", "best_interior"), ("_pc", "polish_crate"), ("_edge", "best_edge")):
            r = ms[bid].get(key)
            if r is None:
                continue
            p1 = " ".join(repr(v) for v in f["params"])
            p2 = " ".join(repr(v) for v in r["params"])
            chunks.append(f"T {bid}{tag} {len(rows)} {p1} {p2}\n" + "\n".join(rows) + "\n")
            order.append((bid + tag, rows))
    open(f"{DATA}/eval_in.txt", "w").write("".join(chunks))
    rust("eval", f"{DATA}/eval_in.txt", f"{DATA}/eval_out.txt")
    lines = open(f"{DATA}/eval_out.txt").read().splitlines()
    res, k = {}, 0
    for tid, rows in order:
        head = lines[k].split()
        if head[0] != "R" or head[1] != tid:
            raise RuntimeError(f"unexpected eval header for {tid}: {lines[k]!r}")
        t1, t2 = float(head[2]), float(head[3])
        vals = np.array([[float(v) for v in lines[k + 1 + i].split()] for i in range(len(rows))])
        k += 1 + len(rows)
        a, b = vals[:, :5], vals[:, 5:]
        with np.errstate(invalid="ignore", divide="ignore"):
            den = np.maximum(np.abs(a), np.abs(b))
            rel = np.where(den == 0, 0.0, np.abs(a - b) / den)
        counts = np.array([float(r.split()[3]) for r in rows])
        sums = (counts @ a[:, 4], counts @ b[:, 4])
        res[tid] = dict(total_crate=t1, total_mine=t2, gap=t2 - t1, max_fc_rel=float(np.nanmax(rel)) if np.isfinite(rel).any() else None,
                        base52_rel=float(abs(sums[0] - sums[1]) / max(abs(sums[0]), abs(sums[1]))) if max(abs(sums[0]), abs(sums[1])) > 0 else 0.0,
                        nan_forecasts=int(np.isnan(rel).sum()), worst_fc=int(np.nanargmax(np.nanmax(rel, axis=1))) if np.isfinite(rel).any() else None,
                        worst_hist=rows[int(np.nanargmax(np.nanmax(rel, axis=1)))] if np.isfinite(rel).any() else None)
    json.dump(res, open(f"{DATA}/eval.json", "w"), indent=1)
    print("eval done:", len(res), "tasks")


# ---------- report ----------
def stage_report():
    fits = read_crate_fits()
    ms = json.load(open(f"{DATA}/ms.json"))
    ev = json.load(open(f"{DATA}/eval.json"))
    meta = json.load(open(f"{DATA}/bases.json"))
    rows = []
    for b in meta:
        bid = b["id"]
        f = fits[bid]
        m = ms[bid]
        e = ev.get(bid)
        ep = ev.get(bid + "_pc")
        d = dict(id=bid, group=b["group"], customers=b["n_customers"], opps=[c[0] for c in b["cohorts"]], distinct=b["distinct"],
                 true=b["params"], nonbuyer=b["nonbuyer_share"], crate_err=f.get("err"),
                 converged=bool(f.get("converged")), at_bound=bool(f.get("at_bound")), crate_ll=f.get("ll"), crate_params=f.get("params"),
                 crate_runaway=bool(f.get("params") and (max(f["params"]) > 1e4 or min(f["params"]) < 1e-4)),
                 clusters=m["n_clusters"], n_interior=m["n_interior"], n_edge=m["n_edge"])
        d["gap"] = e["gap"] if e else None
        d["fc"] = e["max_fc_rel"] if e else None
        d["my_params"] = m["best_interior"]["params"] if m["best_interior"] else None
        d["second_max"] = bool(e and e["gap"] > GAP_TOL and e["max_fc_rel"] is not None and e["max_fc_rel"] > FC_TOL)  # rule 1, by the letter
        d["flat_ridge"] = bool(e and abs(e["gap"]) <= GAP_TOL and e["max_fc_rel"] is not None and e["max_fc_rel"] > FC_TOL)
        be, bi = m["best_edge"], m["best_interior"]
        # edge column: the highest end of the multi-start is at the edge (no interior end, or an edge end above the best interior end)
        d["edge_best"] = bool(be and (bi is None or be["ll_mine"] > bi["ll_mine"] + GAP_TOL))
        ll_ref = max([v for v in (f.get("ll"), bi["ll_mine"] if bi else None) if v is not None], default=None)
        d["edge_gap"] = (be["ll_mine"] - ll_ref) if (be and ll_ref is not None) else None
        # refinement, reported next to the letter of rule 1: the interior end must be a stationary point (max |gradient of the
        # total log likelihood in log parameters| < 1e-3) and no edge end may lie above it
        d["grad_mine"] = None
        if bi:
            n_, tx_, x_, c_ = load_base(bid)
            _, g = objective(np.log(bi["params"]), term_matrix(n_, tx_, x_), c_, c_.sum())
            d["grad_mine"] = float(np.abs(g).max() * c_.sum())
        d["second_max_strict"] = bool(d["second_max"] and d["grad_mine"] < 1e-3 and not d["edge_best"])
        d["clean"] = bool(f.get("converged") and not d["crate_runaway"])
        d["pc_gap"] = ep["gap"] if ep else None  # polish from the crate's own point, minus crate ll (crate's likelihood)
        d["pc_fc"] = ep["max_fc_rel"] if ep else None
        d["worst_hist"] = e["worst_hist"] if e else None
        d["nan_fc"] = e["nan_forecasts"] if e else None
        rows.append(d)
    json.dump(rows, open(f"{DATA}/results.json", "w"), indent=1)
    import csv
    with open(f"{ROOT}/results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "group", "customers", "opps", "distinct", "converged", "at_bound", "crate_runaway", "crate_ll", "gap", "max_fc_rel", "second_max",
                    "flat_ridge", "edge_best", "edge_gap", "pc_gap", "pc_fc", "clusters", "n_interior", "n_edge", "crate_err"])
        for d in rows:
            w.writerow([d[k] if not isinstance(d[k], list) else "/".join(map(str, d[k])) for k in
                        ["id", "group", "customers", "opps", "distinct", "converged", "at_bound", "crate_runaway", "crate_ll", "gap", "fc", "second_max",
                         "flat_ridge", "edge_best", "edge_gap", "pc_gap", "pc_fc", "clusters", "n_interior", "n_edge", "crate_err"]])
    names = {"a": "(a) ordinary", "b": "(b) many non-buyers", "c": "(c) small cohorts", "d": "(d) short histories"}
    out = ["| group | bases | crate converged | second max, rule 1 by the letter | same, stationary and not beaten by an edge end | edge best | crate at bound | crate converged with a parameter beyond 1e4 or below 1e-4 | flat ridge | largest gap | largest forecast diff (gap >= -1e-8) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = [("a",), ("b",), ("c",), ("d",), ("a", "b", "c", "d")]
    for gs in groups:
        sub = [d for d in rows if d["group"] in gs]
        label = names[gs[0]] if len(gs) == 1 else "all"
        gaps = [d["gap"] for d in sub if d["gap"] is not None]
        fcs = [d["fc"] for d in sub if d["fc"] is not None and d["gap"] >= -GAP_TOL]
        out.append(f"| {label} | {len(sub)} | {sum(d['converged'] for d in sub)} | {sum(d['second_max'] for d in sub)} | {sum(d['second_max_strict'] for d in sub)} | {sum(d['edge_best'] for d in sub)} | "
                   f"{sum(d['at_bound'] for d in sub)} | {sum(d['converged'] and d['crate_runaway'] for d in sub)} | {sum(d['flat_ridge'] for d in sub)} | {max(gaps):.3e} | {max(fcs):.3e} |")
    out += ["", "Clean subset (crate converged and no parameter beyond 1e4 or below 1e-4):", "| group | bases | with an interior end | largest gap | largest forecast diff | largest forecast diff where gap >= -1e-8 |", "|---|---|---|---|---|---|"]
    for gs in groups:
        sub = [d for d in rows if d["group"] in gs and d["clean"]]
        lab = names[gs[0]] if len(gs) == 1 else "all"
        wi = [d for d in sub if d["gap"] is not None]
        out.append(f"| {lab} | {len(sub)} | {len(wi)} | {max(d['gap'] for d in wi):.3e} | {max(d['fc'] for d in wi):.3e} | {max([d['fc'] for d in wi if d['gap'] >= -GAP_TOL] or [0]):.3e} |")
    print("\n".join(out))
    open(f"{ROOT}/table.md", "w").write("\n".join(out) + "\n")
    for b in ("b",):
        for t in (0.4, 0.6, 0.8):
            sub = [d for d, bb in zip(rows, meta) if bb["group"] == "b" and bb["target_share"] == t]
            print(f"  non-buyer {int(t*100)}%: bases {len(sub)}, converged {sum(d['converged'] for d in sub)}, second max {sum(d['second_max'] for d in sub)}, "
                  f"edge best {sum(d['edge_best'] for d in sub)}, largest gap {max(d['gap'] for d in sub if d['gap'] is not None):.3e}, "
                  f"largest fc {max(d['fc'] for d in sub if d['fc'] is not None):.3e}, realised share {np.mean([d['nonbuyer'] for d in sub]):.3f}")
    # Converged fits whose best end at the edge (rule 2, not counted as a second maximum) scores higher than the
    # crate's fit by the crate's own likelihood. Added after the run of 2026-11-20 on macOS; it changes no rule.
    edge_rows = []
    for d in rows:
        e = ev.get(d["id"] + "_edge")
        if d["converged"] and e and e["gap"] > 0:
            edge_rows.append((d["id"], e["gap"], e["max_fc_rel"], e["base52_rel"]))
    lines = [f"Converged fits whose best edge end has a higher log likelihood by the crate's own likelihood: {len(edge_rows)}", "",
             "| id | gain in total log likelihood | largest relative forecast difference | relative difference of the base's expected purchases over 52 opportunities |",
             "|---|---|---|---|"]
    fmt = lambda v: "n/a" if v is None else f"{v:.3e}"
    lines += [f"| {i} | {fmt(g)} | {fmt(f)} | {fmt(t)} |" for i, g, f, t in sorted(edge_rows)]
    print("\n" + "\n".join(lines))
    open(f"{ROOT}/edge.md", "w").write("\n".join(lines) + "\n")
    print("\nBases that count (rule 1):")
    for d in rows:
        if d["second_max"]:
            print(d["id"], "true", [round(v, 3) for v in d["true"]], "customers", d["customers"], "opps", d["opps"], "crate", [f"{v:.4g}" for v in d["crate_params"]],
                  "mine", [f"{v:.4g}" for v in d["my_params"]], "gap", f"{d['gap']:.3e}", "fc", f"{d['fc']:.3e}", "polish-from-crate gap", d["pc_gap"], "crate converged", d["converged"], "crate at bound", d["at_bound"], "stationary grad", d["grad_mine"], "edge best", d["edge_best"], "edge gap", d["edge_gap"])


if __name__ == "__main__":
    _prepare_workspace()
    {"gen": stage_gen, "check": stage_check, "fit": stage_fit, "ms": stage_ms, "eval": stage_eval, "report": stage_report}[sys.argv[1]]()
