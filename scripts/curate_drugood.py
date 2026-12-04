"""Run the official DrugOOD curation pipeline without installing mmcv/torch.

Replicates tools/curate.py's flow with an mmcv shim and a stub for
drugood.core (the only symbol used by the curator is make_dirs).

    .venv/Scripts/python.exe scripts/curate_drugood.py --db <chembl_29.db> \
        --subset lbap_core_ic50_scaffold --out results/drugood
"""
import argparse
import json
import os
import random
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "mmcv_shim"))
sys.path.insert(0, os.path.join(ROOT, "external", "DrugOOD"))


def _install_stubs():
    """Stub the deep-learning deps that DrugOOD imports only for ``collect_env``.

    ``drugood/utils/__init__.py`` imports ``collect_env``, which pulls in DGL,
    DGL-Life, torch_scatter and torch_sparse at import time. None of them has a
    py3.13 CPU wheel here, and curation never builds a graph (the sample
    filters in ``noises/core.py`` are disabled, so ``smile2graph`` is not
    called). Empty modules are enough to import the curator.
    """
    import mmcv
    if not hasattr(mmcv, "utils"):                # mmcv shim has no submodule
        import logging

        def get_logger(name, log_file=None, log_level=logging.INFO,
                       file_mode="w"):
            logger = logging.getLogger(name)
            if not logger.handlers:
                h = logging.StreamHandler()
                h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s",
                                                 "%H:%M:%S"))
                logger.addHandler(h)
            if log_file:
                fh = logging.FileHandler(log_file, mode=file_mode,
                                         encoding="utf-8")
                logger.addHandler(fh)
            logger.setLevel(log_level)
            return logger

        utils = types.ModuleType("mmcv.utils")
        utils.collect_env = lambda *a, **k: {}
        utils.get_git_hash = lambda *a, **k: "unknown"
        utils.get_logger = get_logger
        sys.modules["mmcv.utils"] = utils
        mmcv.utils = utils
    for name in ("dgl", "dgllife", "torch_scatter", "torch_sparse"):
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except Exception:                          # noqa: BLE001
            mod = types.ModuleType(name)
            mod.__version__ = "0.0.0-stub"
            sys.modules[name] = mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="path to chembl_29.db")
    ap.add_argument("--subset", default="lbap_core_ic50_scaffold")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "drugood"))
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--no-prefilter", action="store_true",
                    help="keep the official query (full ACTIVITIES scan)")
    args = ap.parse_args()

    _install_stubs()

    # stub drugood.core BEFORE importing the curators (curator.py only needs
    # make_dirs; the real drugood.core pulls in the torch training runner)
    import drugood                                        # noqa: F401
    core_stub = types.ModuleType("drugood.core")
    core_stub.make_dirs = lambda p: os.makedirs(p, exist_ok=True)
    sys.modules["drugood.core"] = core_stub
    sys.modules["drugood"] = drugood

    from mmcv import Config
    from drugood.curators import GenericCurator

    cfg_path = os.path.join(ROOT, "external", "DrugOOD", "configs", "curators",
                            f"{args.subset}.py")
    cfg = Config.fromfile(cfg_path)
    cfg.path.source_root = args.db
    cfg.path.target_root = args.out

    random.seed(args.seed)
    np.random.seed(args.seed)

    curator = GenericCurator(cfg)
    # The official query pulls every row of ACTIVITIES (~16 M in ChEMBL 29),
    # which materialises >10 GB of Python tuples before the assay filter ever
    # runs. `noises/core.py` keeps `measurement_type=['IC50']` only, so pushing
    # that one predicate into SQL is semantically identical and 16x smaller.
    q = ("select ASSAY_ID, MOLREGNO, STANDARD_VALUE, STANDARD_RELATION, "
         "STANDARD_UNITS, STANDARD_TYPE, PCHEMBL_VALUE from ACTIVITIES")
    if not args.no_prefilter:
        q += " where STANDARD_TYPE = 'IC50'"
        print("prefilter:", q, flush=True)
    data = curator.data_loading(sql_query=q)
    print("loaded", sum(len(v) for v in data.values()), "raw rows")
    data = curator.noise_filtering(data)
    print("after noise filtering:", len(data))
    data = curator.uncertainty_processing(data)
    data = curator.classification_label_generating(data)
    data = curator.data_splitting(data)
    curator.data_saving(data)
    try:
        curator.statistics_reporting()
    except ModuleNotFoundError as e:      # prettytable is only for the printout
        print("statistics_reporting skipped:", e)
    print("statistics:", json.dumps(curator.statistics, indent=1, default=str))


if __name__ == "__main__":
    main()
