"""Run the authors' Actuarial NAM pipeline on any configured dataset.

Model code is executed verbatim from the authors' beMTPL97 notebook; only dataset-specific
literals (variable lists, monotone variable, selected pairs) are substituted, and progress
bars are switched off.

  python anam_generic.py <dataset> select            # stage 2: rank all pairs
  python anam_generic.py <dataset> fit <seed> [row]  # final model; row = Table E.1 row (1, 3 or 5; default 1)
Outputs go to realdata/outputs/out_<dataset>[_hp<row>]/.
"""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from itertools import combinations
import numpy as np
import tensorflow as tf
import tensorflow_lattice as tfl
from tensorflow import keras
from keras.models import Sequential, Model, clone_model
from keras.layers import (Dense, Input, Multiply, Embedding, Reshape, Concatenate, Dropout,
                          BatchNormalization, Layer, Activation)
from keras.callbacks import EarlyStopping
from keras.metrics import RootMeanSquaredError, MeanAbsoluteError
from keras import backend as K
import keras_tuner as kt
from ds_config import prepare, HERE, THIRD, OUTPUTS

ds, mode = sys.argv[1], sys.argv[2]
OUT = os.path.join(OUTPUTS, f"out_{ds}"); os.makedirs(OUT, exist_ok=True)
P = prepare(ds)
cfg = P["cfg"]; cat_vars = P["cat_vars"]; all_vars = P["all_vars"]
X_train = P["X_train"]; train, val, test = P["train"], P["val"], P["test"]
y_train, y_val, y_test = P["y_train"], P["y_val"], P["y_test"]
imp_vars = cat_vars + P["num_vars"]          # all main effects kept (stage 1 skipped)
MONO = cfg["mono"]

src = open(os.path.join(THIRD, "beMTPL97_code.py")).read().splitlines()
seg = lambda a, b: "\n".join(src[a - 1:b])


def sub(text, pairs):
    for old, new in pairs:
        n = text.count(old)
        assert n >= 1, f"pattern not found: {old!r}"
        text = text.replace(old, new)
    return text


exec(seg(150, 194)); exec(seg(198, 234))    # create_subnet, AddSubnetOutput, add_calibrate_layer, smoothness

if mode == "select":
    keras.utils.set_random_seed(2000)
    n_sel = cfg["select_rows"]
    if n_sel:   # pair ranking on a training subsample (compute), same validation set
        idx = np.random.default_rng(0).choice(len(train), n_sel, replace=False)
        train_sel, y_sel = train[idx], np.asarray(y_train)[idx]
    else:
        train_sel, y_sel = train, np.asarray(y_train)
    code = seg(345, 486)
    code = sub(code, [
        ('monotonicity_list = {"bm" : "increasing"}', "monotonicity_list = MONO"),
        ('imp_vars = ["ageph", "bm", "power", "lat", "long", "fuel", "agec"]', "imp_vars = IMP"),
        ("X_train_split.append(train[:, all_vars.index(var)])", "X_train_split.append(train_sel[:, all_vars.index(var)])"),
        ("model_main_effect.fit(X_train_split, y_train,", "model_main_effect.fit(X_train_split, y_sel,"),
        ("model_pairwise.fit(X_train_split, y_train,", "model_pairwise.fit(X_train_split, y_sel,"),
        ("validation_data = (X_val_split, y_val))", "validation_data = (X_val_split, y_val), verbose = 0)"),
        ("model_pairwise.evaluate(X_val_split, y_val, batch_size = 5_000)",
         "model_pairwise.evaluate(X_val_split, y_val, batch_size = 5_000, verbose = 0)"),
    ])
    t0 = time.time()
    g = dict(globals()); g.update(MONO=MONO, IMP=imp_vars)
    exec(code, g)
    ranked = sorted(g["interaction_loss"].items(), key=lambda kv: kv[1])
    res = {"main_val_loss": g["main_val_loss"], "ranked": ranked,
           "selected": [k.split("_", 1) for k, _ in ranked[:cfg["n_pairs"]]],
           "train_rows_used": int(len(train_sel)), "secs": round(time.time() - t0)}
    json.dump(res, open(os.path.join(OUT, "selection.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

elif mode == "fit":
    seed = int(sys.argv[3])
    HP_ROW = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    if HP_ROW != 1:
        OUT = os.path.join(OUTPUTS, f"out_{ds}_hp{HP_ROW}"); os.makedirs(OUT, exist_ok=True)
    INTER = [tuple(p) for p in sel["selected"]]
    SMOOTH = [v for v in P["num_vars"]]
    code = sub(seg(510, 642), [
        ('smooth_vars = ["ageph","bm","power","lat","long","agec"]', "smooth_vars = SMOOTH"),
        ('interactions = [("long","agec"),("power","long"),("fuel","agec"),("lat","long"),("ageph","agec")]',
         "interactions = INTER"),
        ('monotonicity = {"bm": "increasing"}', "monotonicity = MONO"),
    ])
    g = dict(globals()); g.update(SMOOTH=SMOOTH, INTER=INTER)
    exec(code, g)
    build_NAM = g["build_NAM"]
    X_train_split = [train[:, all_vars.index(v)] for v in ["expo"] + imp_vars]
    X_val_split = [val[:, all_vars.index(v)] for v in ["expo"] + imp_vars]
    X_test_split = [test[:, all_vars.index(v)] for v in ["expo"] + imp_vars]
    hp = kt.HyperParameters()
    TABLE_E1 = {  # Laub, Pho & Wong (2026), Table E.1, rows 1, 3 and 5
        1: (20, 3, 140, 2, 20, 18, 9.34e-4, 1.0038e-2),
        3: (20, 2, 100, 2, 20, 14, 6.63e-4, 2.6780e-2),
        5: (20, 5, 100, 4, 30, 6, 4.36e-4, 7.515e-3)}
    keys = ["num_neurons_main", "num_layers_main", "num_neurons_int", "num_layers_int",
            "num_keypoints", "num_vertices", "lambd_mc", "lambd_smoothness"]
    for k, v in zip(keys, TABLE_E1[HP_ROW]):
        hp.Fixed(k, v)
    keras.utils.set_random_seed(seed)
    model = build_NAM(hp)
    t0 = time.time()
    hist = model.fit(X_train_split, np.asarray(y_train), epochs=5_000, batch_size=10_000,
                     validation_data=(X_val_split, np.asarray(y_val)),
                     callbacks=[EarlyStopping(patience=100, restore_best_weights=True)], verbose=0)
    secs = time.time() - t0
    _, nll, rmse, mae = model.evaluate(X_test_split, np.asarray(y_test), batch_size=10_000, verbose=0)
    names = imp_vars + [f"{a}:{b}" for a, b in INTER]
    subm = Model(inputs=model.inputs, outputs=model.get_layer("subnet_output").output)
    comp = subm.predict(X_train_split, batch_size=20_000, verbose=0)
    bias = float(model.get_layer("sum_output").get_weights()[0][0])
    np.savez_compressed(os.path.join(OUT, f"seed{seed}.npz"), comp_train=comp, names=np.array(names),
                        bias=bias, expo_train=X_train_split[0])
    res = {"seed": seed, "test_nll": nll, "test_rmse": rmse, "test_mae": mae,
           "epochs": len(hist.history["loss"]), "secs": round(secs, 1), "pairs": INTER, "imp_vars": imp_vars, "hp_row": HP_ROW}
    json.dump(res, open(os.path.join(OUT, f"seed{seed}.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["seed", "test_nll", "epochs", "secs"]}))
