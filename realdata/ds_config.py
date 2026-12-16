"""Dataset configurations and preprocessing shared by the generic ANAM pipeline and its analysis.

Each dataset is prepared the way the authors prepared beMTPL97: exposure passed through,
categorical variables ordinal-encoded (embeddings for main effects), numeric variables
standardised, and a 60:20:20 split with random_state=1.
"""
import os
import numpy as np
import pandas as pd
import pyreadr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import make_column_transformer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
THIRD = os.path.join(ROOT, "third_party")
CAS = os.path.join(ROOT, "data", "casdata_export")
OUTPUTS = os.path.join(HERE, "outputs")


def _bemtpl97():
    d = pyreadr.read_r(os.path.join(THIRD, "Actuarial-NAM/data/beMTPL97.rda"))["beMTPL97"]
    c = d.drop(columns=["id", "claim", "amount", "average", "postcode"]).reset_index(drop=True)
    return c.rename(columns={"nclaims": "y"})


def _fremtpl2():
    f = pd.read_csv(os.path.join(CAS, "freMTPL2freq.csv.gz"))
    # standard cleaning (Noll, Salzmann & Wuthrich 2020)
    f["expo"] = f.Exposure.clip(upper=1.0)
    f["y"] = f.ClaimNb.clip(upper=4)
    f["VehAge"] = f.VehAge.clip(upper=20)
    f["DrivAge"] = f.DrivAge.clip(upper=90)
    f["BonusMalus"] = f.BonusMalus.clip(upper=150)
    f["Density"] = np.log(f.Density)
    return f[["expo", "y", "VehBrand", "VehGas", "Area", "Region",
              "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]].reset_index(drop=True)


def _ausprivauto():
    a = pd.read_csv(os.path.join(CAS, "ausprivauto0405.csv.gz"))
    veh = {"youngest cars": 1, "young cars": 2, "old cars": 3, "oldest cars": 4}
    drv = {"youngest people": 1, "young people": 2, "working people": 3, "older work. people": 4,
           "old people": 5, "oldest people": 6}
    out = pd.DataFrame({"expo": a.Exposure, "y": a.ClaimNb, "VehBody": a.VehBody, "Gender": a.Gender,
                        "VehValue": np.log1p(a.VehValue), "VehAge": a.VehAge.map(veh), "DrivAge": a.DrivAge.map(drv)})
    assert out.isna().sum().sum() == 0
    return out


CONFIGS = {
    "bemtpl97": dict(load=_bemtpl97, cat_vars=["coverage", "sex", "fuel", "use", "fleet"],
                     num_vars=["ageph", "bm", "power", "agec", "long", "lat"], mono={"bm": "increasing"},
                     n_pairs=5, select_rows=None),
    "fremtpl2": dict(load=_fremtpl2, cat_vars=["VehBrand", "VehGas", "Area", "Region"],
                     num_vars=["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"],
                     mono={"BonusMalus": "increasing"}, n_pairs=5, select_rows=150_000),
    "ausprivauto": dict(load=_ausprivauto, cat_vars=["VehBody", "Gender"],
                        num_vars=["VehValue", "VehAge", "DrivAge"], mono={}, n_pairs=3, select_rows=None),
}


def prepare(name):
    cfg = CONFIGS[name]
    c = cfg["load"]()
    cat_vars, num_vars = cfg["cat_vars"], cfg["num_vars"]
    all_vars = ["expo"] + cat_vars + num_vars
    for v in cat_vars:
        c[v] = c[v].astype(str)
    X_main, X_test, y_main, y_test = train_test_split(c[all_vars], c["y"], test_size=0.2, random_state=1)
    X_train, X_val, y_train, y_val = train_test_split(X_main, y_main, test_size=0.25, random_state=1)
    ct = make_column_transformer(("passthrough", ["expo"]), (OrdinalEncoder(), cat_vars),
                                 remainder=StandardScaler(), verbose_feature_names_out=False)
    train = ct.fit_transform(X_train); val = ct.transform(X_val); test = ct.transform(X_test)
    assert list(ct.get_feature_names_out()) == all_vars
    return dict(cfg=cfg, cat_vars=cat_vars, num_vars=num_vars, all_vars=all_vars,
                X_train=X_train, X_val=X_val, X_test=X_test, y_train=y_train, y_val=y_val, y_test=y_test,
                train=train, val=val, test=test)
