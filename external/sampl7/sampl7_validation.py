"""Score the two frozen scaffold models against published SAMPL7 logD7.4."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem


SOURCE = (
    "https://raw.githubusercontent.com/samplchallenges/SAMPL7/"
    "56c855eb7b95c1aef968285c4f2e9fdc54352182/physical_property/"
)
INPUTS = {
    "sampl_structures.csv": ("SAMPL7_molecule_ID_and_SMILES.csv",
                              "d54066a53e21f9fc2c4ed0957233cf677c60bd44"),
    "sampl_measurements.csv": ("experimental_data/Experimental_Properties_of_SAMPL7_Compounds.csv",
                                "ca2ba9a3e55581d140ff2fc8eafc2d7fff540a77"),
}
MODELS = {"svr_desc": "desc", "clogp_linear": "clogp"}


def source_table(cache, name):
    relative_url, blob_id = INPUTS[name]
    path = cache / name
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(SOURCE + relative_url, timeout=60) as response:
            payload = response.read()
    blob = b"blob " + str(len(payload)).encode() + b"\0" + payload
    if hashlib.sha1(blob).hexdigest() != blob_id:
        raise ValueError(f"SAMPL7 source mismatch: {name}")
    if not path.exists():
        path.write_bytes(payload)
    return pd.read_csv(path)


def verify(repo, relative_path, expected):
    if hashlib.sha256((repo / relative_path).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Freeze manifest mismatch: {relative_path}")


def connectivity(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    key = Chem.MolToInchiKey(molecule)
    if not key:
        raise ValueError(f"No InChIKey for {smiles}")
    return key.split("-")[0]


def run(repo, cache, out):
    sys.path.insert(0, str(repo / "src"))
    from logd import config, data, featurize, similarity

    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((repo / "results/freeze_manifest.json").read_text())
    split = manifest["splits"]["scaffold"]
    if split["preregistered_selected_model"] != "svr_desc":
        raise ValueError("Selected model has changed")
    for module in ("config", "data", "featurize", "models", "similarity"):
        path = f"src/logd/{module}.py"
        verify(repo, path, manifest["code_sha256"][path])
    curated_path = "data/processed/logd74_curated.csv"
    train_path = "artifacts/scaffold/partition_train.csv"
    verify(repo, curated_path, manifest["data_sha256"][curated_path])
    verify(repo, train_path, split["frozen_partition_sha256"][train_path])
    for model in MODELS:
        path = f"artifacts/scaffold/{model}.joblib"
        verify(repo, path, split["frozen_estimator_sha256"][path])

    table = source_table(cache, "sampl_structures.csv")
    table.columns = ["molecule_id", "source_smiles"]
    measured = source_table(cache, "sampl_measurements.csv").rename(
        columns={"Molecule ID": "molecule_id", "logD7.4": "observed_logd74"}
    )
    expected_ids = {f"SM{i}" for i in range(25, 47)}
    for frame in (table, measured):
        if set(frame.molecule_id) != expected_ids or len(frame) != 22:
            raise ValueError("Unexpected SAMPL7 IDs")
    table["smiles"] = [data.standardise(s)[0] for s in table.source_smiles]
    table["connectivity"] = table.smiles.map(connectivity)
    if table.connectivity.duplicated().any():
        raise ValueError("Duplicate connectivity within external panel")
    original = pd.read_csv(repo / curated_path, usecols=[config.SMILES_COL]).smiles
    table["overlaps_original"] = table.connectivity.isin(set(original.map(connectivity)))
    train = pd.read_csv(repo / train_path, usecols=[config.SMILES_COL]).smiles.tolist()
    table["nearest_train_tanimoto"] = similarity.nearest_train_similarity(table.smiles.tolist(), train)
    for model, block in MODELS.items():
        estimator = joblib.load(repo / f"artifacts/scaffold/{model}.joblib")
        features = featurize.featurize(table.smiles.tolist(), block)
        table[model] = estimator.predict(features)

    table = table.merge(measured[["molecule_id", "observed_logd74"]], validate="one_to_one")
    scored = ~table.overlaps_original
    metrics = {}
    for model in MODELS:
        table[f"{model}_error"] = table[model] - table.observed_logd74
        residual = table.loc[scored, f"{model}_error"]
        if residual.empty or not np.isfinite(residual).all():
            raise ValueError("Empty evaluation or non-finite error")
        metrics[model] = {"rmse": float(np.sqrt(np.mean(residual**2))),
                          "mae": float(residual.abs().mean()),
                          "mean_signed_error": float(residual.mean())}
    table.to_csv(out / "predictions.csv", index=False, float_format="%.10f")
    summary = {"external": len(table), "original": len(original), "training": len(train),
               "overlap": int(table.overlaps_original.sum()), "scored": int(scored.sum()),
               "metrics": metrics}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo.resolve(), args.cache, args.out)
