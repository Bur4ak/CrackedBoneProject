"""
calib.py — Kalibrator siniflari (ORTAK MODUL)
----------------------------------------------
NEDEN AYRI DOSYA:
joblib/pickle bir nesneyi kaydederken sinifin KENDISINI degil, nereden
import edilecegini yazar. Siniflar 06_calibrate.py icinde tanimliyken
kayit "__main__.Platt" diyordu; 07_triage_sim.py calisinca __main__ artik
07 oldugu icin sinif bulunamiyordu:
    AttributeError: Can't get attribute 'Platt' on <module '__main__' ...>
Siniflar burada oldugunda kayit "calib.Platt" olur ve her script yukleyebilir.

AYRICA: parametreler JSON'a da yaziliyor (params/from_params). Boylece
pickle'a hic ihtiyac kalmiyor - insan tarafindan okunabilir, git dostu,
kutuphane surumune bagimli degil.
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Ident:
    """Kalibrasyon yok - ham olasiligi aynen dondurur."""
    name = "raw"

    def fit(self, p, y):
        return self

    def predict(self, p):
        return np.asarray(p, float)

    def params(self):
        return {}

    @classmethod
    def from_params(cls, d):
        return cls()


class Platt:
    """Logit uzerinde lojistik regresyon: p' = sigmoid(a*logit(p) + b).
    Iki parametre, KESIN MONOTON -> siralamayi birebir korur."""
    name = "platt"

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        self.a = float(self.lr.coef_[0][0])
        self.b = float(self.lr.intercept_[0])
        return self

    def predict(self, p):
        z = self.a * logit(np.asarray(p, float)) + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def params(self):
        return {"a": self.a, "b": self.b}

    @classmethod
    def from_params(cls, d):
        o = cls()
        o.a, o.b = float(d["a"]), float(d["b"])
        return o


class Iso:
    """Isotonic regresyon: en iyi kalibrasyon ama parcali sabit ->
    beraberlik uretir, kuyruk siralamasini bozar."""
    name = "isotonic"

    def fit(self, p, y):
        self.ir = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.ir.predict(np.asarray(p, float))

    def params(self):
        return {"x": self.ir.X_thresholds_.tolist(),
                "y": self.ir.y_thresholds_.tolist()}

    @classmethod
    def from_params(cls, d):
        o = cls()
        o.ir = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        o.ir.fit(np.array(d["x"]), np.array(d["y"]))
        return o


METHODS = {"raw": Ident, "platt": Platt, "isotonic": Iso}


def load_from_json(path):
    """calibration.json icindeki method + calibrator_params'tan kalibratoru kurar."""
    d = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
    return METHODS[d["method"]].from_params(d["calibrator_params"])


from pathlib import Path  # noqa: E402  (load_from_json icin)