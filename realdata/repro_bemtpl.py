"""Reproduce the final Actuarial NAM on beMTPL97 with the authors' own code.

The model-building functions are taken verbatim from the authors' notebook (beMTPL97.ipynb,
github.com/tupho289/Actuarial-NAM) and executed here; only the hyperparameter search is replaced
by the best configuration reported in the paper (Table E.1, first row).

Usage: python repro_bemtpl.py <seed>      (writes to realdata/outputs/out_bemtpl97/)
Saves: test metrics, training-set component outputs, grid evaluations of every shape function.
"""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import pyreadr
import tensorflow as tf
import tensorflow_lattice as tfl
from tensorflow import keras
from keras.models import Sequential, Model
from keras.layers import (Dense, Input, Multiply, Embedding, Reshape, Concatenate, Dropout,
                          BatchNormalization, Layer, Activation)
from keras.callbacks import EarlyStopping
from keras.metrics import RootMeanSquaredError, MeanAbsoluteError
from keras import backend as K
import keras_tuner as kt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import make_column_transformer

HERE = os.path.dirname(os.path.abspath(__file__))
THIRD = os.path.join(os.path.dirname(HERE), "third_party")
seed = int(sys.argv[1])
out_dir = os.path.join(HERE, "outputs", "out_bemtpl97")
os.makedirs(out_dir, exist_ok=True)

# ---------------- authors' data preparation (notebook cells 3, 5, 9, 15, 16) ----------------
data = pyreadr.read_r(os.path.join(THIRD, "Actuarial-NAM/data/beMTPL97.rda"))["beMTPL97"]
claim = data.drop(columns=["id", "claim", "amount", "average", "postcode"]).reset_index(drop=True)
cat_vars = ["coverage", "sex", "fuel", "use", "fleet"]
num_vars = ["ageph", "bm", "power", "agec", "long", "lat"]
all_vars = ["expo"] + cat_vars + num_vars
target_var = "nclaims"
X_main, X_test, y_main, y_test = train_test_split(claim[all_vars], claim[target_var], test_size=0.2, random_state=1)
X_train, X_val, y_train, y_val = train_test_split(X_main, y_main, test_size=0.25, random_state=1)
ct = make_column_transformer(("passthrough", ["expo"]), (OrdinalEncoder(), cat_vars),
                             remainder=StandardScaler(), verbose_feature_names_out=False)
train = ct.fit_transform(X_train); val = ct.transform(X_val); test = ct.transform(X_test)
assert list(ct.get_feature_names_out()) == all_vars

# ---------------- authors' model code, executed verbatim ----------------
src = open(os.path.join(THIRD, "beMTPL97_code.py")).read().splitlines()
seg = lambda a, b: "\n".join(src[a - 1:b])          # 1-based inclusive line ranges
exec(seg(150, 194))      # create_subnet, AddSubnetOutput, add_calibrate_layer
exec(seg(198, 234))      # make_smoothness_penalty
imp_vars = ["ageph", "bm", "power", "lat", "long", "fuel", "agec"]
exec(seg(510, 642))      # build_NAM(hp)

X_train_split, X_val_split, X_test_split = [], [], []
for var in ["expo"] + imp_vars:
    X_train_split.append(train[:, all_vars.index(var)])
    X_val_split.append(val[:, all_vars.index(var)])
    X_test_split.append(test[:, all_vars.index(var)])

# ---------------- best hyperparameters, Table E.1 row 1 ----------------
hp = kt.HyperParameters()
for k, v in {"num_neurons_main": 20, "num_layers_main": 3, "num_neurons_int": 140, "num_layers_int": 2,
             "num_keypoints": 20, "num_vertices": 18, "lambd_mc": 9.34e-4, "lambd_smoothness": 1.0038e-2}.items():
    hp.Fixed(k, v)

keras.utils.set_random_seed(seed)
model_nam = build_NAM(hp)
es = EarlyStopping(patience=100, restore_best_weights=True)
t0 = time.time()
hist = model_nam.fit(X_train_split, y_train, epochs=5_000, batch_size=10_000,
                     validation_data=(X_val_split, y_val), callbacks=[es], verbose=0)
secs = time.time() - t0

_, nll, rmse, mae = model_nam.evaluate(X_test_split, y_test, batch_size=5_000, verbose=0)
_, vnll, _, _ = model_nam.evaluate(X_val_split, y_val, batch_size=5_000, verbose=0)

# ---------------- extract components ----------------
interactions = [("long", "agec"), ("power", "long"), ("fuel", "agec"), ("lat", "long"), ("ageph", "agec")]
names = imp_vars + [f"{a}:{b}" for a, b in interactions]
sub = Model(inputs=model_nam.inputs, outputs=model_nam.get_layer("subnet_output").output)
comp_train = sub.predict(X_train_split, batch_size=10_000, verbose=0)
bias = float(model_nam.get_layer("sum_output").get_weights()[0][0])

# grid: authors' plotting convention (other inputs set to 0 = standardised mean)
def grid_for(var, n):
    col = train[:, all_vars.index(var)]
    return np.unique(col) if var in cat_vars else np.linspace(col.min(), col.max(), n)

grids = {v: grid_for(v, 100) for v in imp_vars}
main_grid = {}
for i, v in enumerate(imp_vars):
    g = grids[v]
    inp = [np.ones_like(g) if w == "expo" else (g if w == v else np.zeros_like(g)) for w in ["expo"] + imp_vars]
    main_grid[v] = sub.predict(inp, verbose=0)[:, i]
pair_grid = {}
for i, (a, b) in enumerate(interactions):
    A, B = np.meshgrid(grids[a], grids[b], indexing="ij")
    inp = []
    for w in ["expo"] + imp_vars:
        inp.append(np.ones(A.size) if w == "expo" else A.ravel() if w == a else B.ravel() if w == b else np.zeros(A.size))
    pair_grid[f"{a}:{b}"] = sub.predict(inp, batch_size=20_000, verbose=0)[:, len(imp_vars) + i].reshape(A.shape)

np.savez_compressed(os.path.join(out_dir, f"seed{seed}.npz"),
                    comp_train=comp_train, names=np.array(names), bias=bias,
                    X_train=np.column_stack(X_train_split[1:]), expo_train=X_train_split[0],
                    y_train=np.asarray(y_train),
                    **{f"grid_{v}": grids[v] for v in imp_vars},
                    **{f"main_{v}": main_grid[v] for v in imp_vars},
                    **{f"pair_{k}": pair_grid[k] for k in pair_grid})
res = {"seed": seed, "test_nll": nll, "test_rmse": rmse, "test_mae": mae, "val_nll": vnll,
       "epochs": len(hist.history["loss"]), "secs": round(secs, 1), "bias": bias,
       "train_means": {n: float(comp_train[:, i].mean()) for i, n in enumerate(names)},
       "train_vars": {n: float(comp_train[:, i].var()) for i, n in enumerate(names)}}
json.dump(res, open(os.path.join(out_dir, f"seed{seed}.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ["seed", "test_nll", "test_rmse", "test_mae", "val_nll", "epochs", "secs"]}))
