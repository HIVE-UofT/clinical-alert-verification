"""Compare selectors on the same affected test sets. Counts are descriptive."""

from pathlib import Path
import pandas as pd
from ensemble_check import POOL, read_csv

out = Path(__file__).resolve().parent / "results"


def run():
    original = read_csv("policies.csv.gz")
    a = original[(original.inclusive == 0) & original.B.isin([5, 50])].copy()
    a = pd.concat([a, read_csv("components.csv.gz")], ignore_index=True)
    cart = read_csv("cart_checks.csv")
    rows = []
    for source, df in [("CART", cart), ("Ensembles", a)]:
        m = df.pivot(index=POOL + ["B"], columns="rule", values="P")
        assert not m.isna().any().any()
        for (b,), mat in m.groupby(["B"]):
            sel = mat.index.to_frame(index=False)
            for cut, ids in [("Primary", sel.t.eq(0.5)), ("Three", sel.t.gt(0))]:
                for test, keep in [
                    ("All", ids),
                    ("d10", ids & sel.wire.eq("d10")),
                    ("binary32", ids & sel.wire.eq("binary32")),
                    ("Reference", ids & sel.wire.isin(["d10", "binary32"])),
                ]:
                    for k in ["All", *sorted(sel.model.unique())]:
                        use = keep if k == "All" else keep & sel.model.eq(k)
                        u = mat.iloc[use.to_numpy()] >= 0.95
                        if not len(u):
                            continue
                        new = u["aggregate"]
                        for rule in u.columns:
                            if rule == "aggregate":
                                continue
                            v = u[rule]
                            rows.append(
                                [
                                    source,
                                    k,
                                    b,
                                    cut,
                                    test,
                                    rule,
                                    len(u),
                                    new.sum(),
                                    v.sum(),
                                    (new & ~v).sum(),
                                    (~new & v).sum(),
                                    (new & v).sum(),
                                    (~new & ~v).sum(),
                                ]
                            )
    pd.DataFrame(
        rows,
        columns="analysis model B cutoffs settings baseline affected ensemble_rule comparator gained lost both neither".split(),
    ).to_csv(out / "paired_targets.csv", index=False)


if __name__ == "__main__":
    run()
