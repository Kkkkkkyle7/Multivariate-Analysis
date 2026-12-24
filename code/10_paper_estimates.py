"""Publish the converged ten-task rotation, boundary strata and weighting comparisons."""
from importlib import import_module
import json
from pathlib import Path

solver = import_module("09_rotation_check")
import numpy as np
import pandas as pd
import common_data as cd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "sensitivity"
PAPER = ROOT / "paper"


def rotation():
    frame = pd.read_csv(RESULTS/"datasets/broad10_panel.csv", index_col=0, float_precision="round_trip")
    x = cd.laplace_logit(frame[cd.BROAD10_COLS].to_numpy(), eps=.005)
    main = solver.check((0, x, 14), details=True)
    archived = pd.read_csv(OUT/"rotation_check.csv", index_col="draw")
    assert len(archived) == 1001 and archived.index.is_unique
    assert archived.em_converged.all() and archived.gradient.max() < 1e-9
    sl = main["schmid_leiman"]
    for k, v in dict(ecv=sl["ecv"], **sl["item_ecv"]).items():
        np.testing.assert_allclose(archived.loc[0,k], v, atol=1e-7)
    (OUT/"primary_rotation.json").write_text(
        json.dumps(main, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    old = json.loads((RESULTS/"module2_efa_cca_eci.json").read_text(encoding="utf8"))
    original = old["part3_efa_oblimin_bifactor"]["broad10_em"]
    print("Primary ECV, original ECV, gradient:", sl["ecv"], original["schmid_leiman"]["ecv"], main["gradient"])
    print("Maximum loading change:", max(abs(np.array(original["models"]["m3"]["oblimin"]["pattern"][k])
                                             -main["pattern"][k]).max() for k in cd.BROAD10_COLS))
    return archived.drop(index=0)


def boundaries(draws):
    low, high = draws.boundary, draws.higher_boundary
    groups = [("全部",low | ~low), ("均未触界", ~low & ~high), ("仅独特方差", low & ~high),
              ("仅高阶载荷", ~low & high), ("两者均触界", low & high)]
    records, lines = [], []
    for name, mask in groups:
        x = draws.loc[mask,"ecv"]*100
        lo, med, hi = x.quantile([.025,.5,.975])
        records.append(dict(group=name,n=len(x),lower=lo,median=med,upper=hi,above_half=int((x>50).sum())))
        lines.append(f"{name} & {len(x)} & {med:.1f} & {lo:.1f} & {hi:.1f} & {(x>50).sum()} " + r"\\")
    df = pd.DataFrame(records)
    assert df.iloc[1:].n.sum() == len(draws)
    df.to_csv(OUT/"boundary_summary.csv", index=False)
    (PAPER/"boundary_rows.tex").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(df.to_string(index=False))


def weighting():
    paired = pd.read_csv(OUT/"paired_summary.csv",index_col="panel")
    records, lines = [], []
    for key, label in [("internal6","六项"),("broad10","十项")]:
        labs = pd.read_csv(OUT/f"{key}_by_lab.csv")
        n = len(labs)
        assert n == paired.loc[key,"labs"]
        signs = 1 - 2*((np.arange(2**n)[:,None] >> np.arange(n)) & 1)
        weights = np.random.default_rng(20261224+n).multinomial(n, np.full(n, 1/n), size=20000)
        for method in ("观测等权","机构等权"):
            if method == "观测等权":
                errors = labs[["sse1","sse2"]].to_numpy()
                baseline = np.sqrt(errors.sum(0)/labs.n.sum())
                boot = np.sqrt((weights @ errors)/(weights @ labs.n.to_numpy())[:,None])
                # Absolute SSE difference and absolute RMSE gap rank swaps identically.
            else:
                errors = labs[["rmse1","rmse2"]].to_numpy()
                baseline = errors.mean(0)
                boot = (weights @ errors)/n
            lower, upper = np.quantile(boot[:,0]-boot[:,1], [.025, .975])
            delta = errors[:,0]-errors[:,1]
            p = np.mean(np.abs(signs @ delta) >= abs(delta.sum()) - 1e-9)
            r1, r2 = baseline
            gain = r1-r2
            expected = paired.loc[key]
            if method == "观测等权":
                np.testing.assert_allclose([gain, lower, upper, p], expected[["gain","lo","hi","p"]])
            else:
                np.testing.assert_allclose(gain, expected.equal_lab_gain)
            records.append(dict(panel=key, method=method, r1=r1, r2=r2, gain=gain,
                                lo=lower, hi=upper, p=p, improved=int((delta>0).sum()), labs=n))
            lines.append(f"{label} & {method} & {r1:.2f} & {r2:.2f} & {gain:.2f} & "
                         f"$[{lower:.2f}, {upper:.2f}]$ & {p:.3f} "+r"\\")
    df = pd.DataFrame(records)
    df.to_csv(OUT/"weighting_summary.csv",index=False)
    (PAPER/"weighting_rows.tex").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    cd.verify_archive()
    boundaries(rotation())
    weighting()
