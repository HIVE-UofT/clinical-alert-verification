from pathlib import Path
import hashlib, zipfile
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

base = Path(__file__).resolve().parent


def read(num, fn, **kw):
    with zipfile.ZipFile(base / "data" / (num + ".zip")) as z:
        return pd.read_csv(z.open(fn), na_values="?", **kw)


def load(name):
    if name == "Breast":
        a = read("17", "wdbc.data", header=None)
        return a.iloc[:, 2:], (a[1] == "M").astype(int)
    if name == "Heart":
        a = read("45", "processed.cleveland.data", header=None)
        return a.iloc[:, :13], (a[13] > 0).astype(int)
    if name == "Diabetes":
        a = (
            read("296", "diabetic_data.csv", low_memory=False)
            .drop_duplicates("patient_nbr")
            .reset_index(drop=True)
        )
        x = a[
            "time_in_hospital num_lab_procedures num_procedures num_medications number_outpatient number_emergency number_inpatient number_diagnoses".split()
        ].copy()
        x["age"] = a.age.str.extract(r"(\d+)")[0].astype(int)
        return x, (a.readmitted == "<30").astype(int)
    assert name == "Support"
    a = pd.read_csv(base / "data/data.csv")
    assert len(a) == a.id.nunique() == 9105 and a.hospdead.sum() == 2360
    return (
        a[
            "age meanbp wblc hrt resp temp pafi alb bili crea sod ph glucose bun urine".split()
        ],
        a.hospdead,
    )


def main():
    out = base / "cache"
    out.mkdir(exist_ok=True)
    hashes = pd.read_csv(base / "reference_hashes.csv")
    manifest = []
    for name in ("Breast", "Heart", "Diabetes", "Support"):
        x, y = load(name)
        for s in range(2028, 2058):
            tr, te = train_test_split(
                np.arange(len(x)), test_size=0.4, random_state=s, stratify=y
            )
            assert not np.intersect1d(tr, te).size
            u = SimpleImputer(strategy="median").fit(x.iloc[tr]).transform(x)
            scaler = StandardScaler().fit(u[tr])
            z = scaler.transform(u)
            assert np.isfinite(z).all()
            digest = hashlib.sha256(z[te].tobytes()).hexdigest()
            ref = hashes[(hashes.data == name) & (hashes.seed == s)].iloc[0]
            assert (
                digest == ref.matrix
                and len(te) == ref.n
                and y.iloc[te].sum() == ref.positives
            )
            np.savez(out / f"{name}_{s}.npz", train=z[tr], X=z[te], y=y.to_numpy()[tr])
            manifest.append(
                [name, s, len(tr), len(te), x.shape[1], int(y.iloc[te].sum()), digest]
            )
        print(name, len(y), len(te), x.shape[1], flush=True)
    (base / "results").mkdir(exist_ok=True)
    pd.DataFrame(
        manifest,
        columns="data seed n_train n_test variables positives test_sha256".split(),
    ).to_csv(base / "results" / "inputs.csv", index=False)


if __name__ == "__main__":
    main()
