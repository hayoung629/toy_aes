"""NumPy로 직접 구현한 신경망 부품 (딥러닝 라이브러리 없음).

- Adam 옵티마이저
- 문자 임베딩 + MLP (띄어쓰기 모델)
- 희소 입력(문자 n-gram) + 밀집 특징을 받는 멀티태스크 MLP (채점 모델)
scipy.sparse는 희소 행렬 곱셈에만 쓴다 (역전파는 직접 구현).
"""
import numpy as np


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, b1, b2, eps, wd
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads):
        self.t += 1
        a = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for k, g in grads.items():
            if isinstance(g, tuple):        # 희소 갱신 (lazy Adam): 배치에 나온 행만 갱신
                rows, g = g
                p, m, v = self.p[k][rows], self.m[k][rows], self.v[k][rows]
                if self.wd:
                    g = g + self.wd * p
                m = self.b1 * m + (1 - self.b1) * g
                v = self.b2 * v + (1 - self.b2) * g * g
                self.m[k][rows], self.v[k][rows] = m, v
                self.p[k][rows] = p - a * m / (np.sqrt(v) + self.eps)
                continue
            if self.wd and k.startswith("W"):
                g = g + self.wd * self.p[k]
            m, v = self.m[k], self.v[k]
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            self.p[k] -= a * m / (np.sqrt(v) + self.eps)


def relu(x):
    return np.maximum(x, 0, out=x)


# ---------------------------------------------------------------- 띄어쓰기 모델
class SpacingMLP:
    """문자 창(window) -> '이 글자 뒤에 띄어쓰기가 오는가' 확률.
    입력: 공백을 뺀 글자열에서 i-L+1..i+R 위치 글자 id (창 길이 W=L+R).
    구조: 임베딩(E) -> concat -> ReLU(H1) -> ReLU(H2) -> sigmoid."""

    def __init__(self, vocab, W=8, E=24, H1=256, H2=128, n_extra=0, seed=0):
        rng = np.random.default_rng(seed)
        f = np.float32
        self.W, self.n_extra = W, n_extra
        d = W * E + n_extra
        self.p = {
            "emb": (rng.standard_normal((vocab, E)) * 0.1).astype(f),
            "W1": (rng.standard_normal((d, H1)) * np.sqrt(2 / d)).astype(f), "b1": np.zeros(H1, f),
            "W2": (rng.standard_normal((H1, H2)) * np.sqrt(2 / H1)).astype(f), "b2": np.zeros(H2, f),
            "W3": (rng.standard_normal((H2, 1)) * np.sqrt(1 / H2)).astype(f), "b3": np.zeros(1, f),
        }

    def forward(self, X):
        """X: (n, W) 글자 id. n_extra > 0이면 X 뒤에 n_extra개 열(이웃 간격의 띄어쓰기 0/1)이 붙어 있다."""
        p = self.p
        ids = X[:, :self.W]
        e = p["emb"][ids].reshape(len(X), -1)
        if self.n_extra:
            e = np.hstack([e, X[:, self.W:].astype(np.float32)])
        h1 = relu(e @ p["W1"] + p["b1"])
        h2 = relu(h1 @ p["W2"] + p["b2"])
        z = (h2 @ p["W3"] + p["b3"])[:, 0]
        return z, (ids, e, h1, h2)

    def backward(self, dz, cache):
        p = self.p
        X, e, h1, h2 = cache
        g = {}
        dz = dz[:, None].astype(np.float32)
        g["W3"], g["b3"] = h2.T @ dz, dz.sum(0)
        dh2 = (dz @ p["W3"].T) * (h2 > 0)
        g["W2"], g["b2"] = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ p["W2"].T) * (h1 > 0)
        g["W1"], g["b1"] = e.T @ dh1, dh1.sum(0)
        de = (dh1 @ p["W1"].T)[:, :e.shape[1] - self.n_extra].reshape(len(X), self.W, -1)
        gemb = np.zeros_like(p["emb"])
        np.add.at(gemb, X.ravel(), de.reshape(-1, de.shape[-1]))
        g["emb"] = gemb
        return g

    def fit(self, X, y, epochs=3, bs=2048, lr=2e-3, seed=0, log=None):
        rng = np.random.default_rng(seed)
        opt = Adam(self.p, lr=lr)
        n = len(X)
        for ep in range(epochs):
            idx = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, bs):
                b = idx[s:s + bs]
                z, c = self.forward(X[b])
                pr = 1 / (1 + np.exp(-z))
                tot += float(-np.sum(y[b] * np.log(pr + 1e-7) + (1 - y[b]) * np.log(1 - pr + 1e-7)))
                opt.step(self.backward((pr - y[b]) / len(b), c))
            opt.lr *= 0.5
            if log:
                log(f"  spacing epoch {ep + 1}: logloss {tot / n:.4f}")
        return self

    def predict(self, X, bs=65536):
        out = [self.forward(X[s:s + bs])[0] for s in range(0, len(X), bs)]
        return 1 / (1 + np.exp(-np.concatenate(out)))


# ---------------------------------------------------------------- 채점 모델
class ScorerMLP:
    """희소 n-gram 입력 Xs(scipy CSR) + 밀집 특징 Xd -> 특성 K개 점수 (멀티태스크).
    h = ReLU(Xs Ws + Xd Wd + b1) -> dropout -> ReLU(h W2 + b2) -> 출력 K개.
    손실: (가중) MSE. K=1이면 단일 특성 모델."""

    def __init__(self, n_sparse, n_dense, K=2, H1=256, H2=64, seed=0):
        rng = np.random.default_rng(seed)
        f = np.float32
        self.p = {
            "Ws": (rng.standard_normal((n_sparse, H1)) * 0.01).astype(f),
            "Wd": (rng.standard_normal((n_dense, H1)) * np.sqrt(2 / max(n_dense, 1))).astype(f),
            "b1": np.zeros(H1, f),
            "W2": (rng.standard_normal((H1, H2)) * np.sqrt(2 / H1)).astype(f), "b2": np.zeros(H2, f),
            "W3": (rng.standard_normal((H2, K)) * np.sqrt(1 / H2)).astype(f), "b3": np.zeros(K, f),
        }
        self.K = K

    def forward(self, Xs, Xd, drop=0.0, rng=None):
        p = self.p
        a1 = np.asarray(Xs @ p["Ws"]) + Xd @ p["Wd"] + p["b1"]
        h1 = relu(a1)
        m1 = None
        if drop:
            m1 = (rng.random(h1.shape) > drop).astype(np.float32) / (1 - drop)
            h1 = h1 * m1
        h2 = relu(h1 @ p["W2"] + p["b2"])
        out = h2 @ p["W3"] + p["b3"]
        return out, (Xs, Xd, h1, m1, h2)

    def backward(self, dout, cache):
        p = self.p
        Xs, Xd, h1, m1, h2 = cache
        g = {}
        g["W3"], g["b3"] = h2.T @ dout, dout.sum(0)
        dh2 = (dout @ p["W3"].T) * (h2 > 0)
        g["W2"], g["b2"] = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ p["W2"].T) * (h1 > 0)
        if m1 is not None:
            dh1 = dh1 * m1
        rows = np.unique(Xs.indices)                       # 배치에 나온 n-gram 열만
        g["Ws"] = (rows, np.asarray(Xs[:, rows].T @ dh1, dtype=np.float32))
        g["Wd"], g["b1"] = Xd.T @ dh1, dh1.sum(0)
        return g

    def fit(self, Xs, Xd, Y, W=None, epochs=8, bs=256, lr=1e-3, wd=1e-5, drop=0.3, seed=0,
            val=None, log=None):
        """Y: (n, K) 목표, W: (n, K) 표본 가중치(없으면 1). val=(Xs, Xd, 평가함수)이면 epoch마다 기록하고
        val 점수가 가장 좋은 epoch의 가중치를 남긴다 (조기 종료)."""
        rng = np.random.default_rng(seed)
        opt = Adam(self.p, lr=lr, wd=wd)
        n = Xs.shape[0]
        W = np.ones_like(Y) if W is None else W
        best, best_p, hist = -np.inf, None, []
        for ep in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, bs):
                b = idx[s:s + bs]
                out, c = self.forward(Xs[b], Xd[b], drop, rng)
                d = (2 * W[b] * (out - Y[b]) / len(b)).astype(np.float32)
                opt.step(self.backward(d, c))
            opt.lr *= 0.7
            if val is not None:
                sc = val[2](self.predict(val[0], val[1]))
                hist.append(sc)
                if log:
                    log(f"  epoch {ep + 1}: val {sc:.4f}")
                if sc > best:
                    best, best_p = sc, {k: v.copy() for k, v in self.p.items()}
        if best_p is not None:
            self.p = best_p
        return hist

    def predict(self, Xs, Xd, bs=4096):
        return np.vstack([self.forward(Xs[s:s + bs], Xd[s:s + bs])[0] for s in range(0, Xs.shape[0], bs)])


class CharLM:
    """가운데 글자를 가린 문자 창 -> 가운데 글자 분포 (softmax). 맞춤법 '놀람도' 특징용.
    구조: 임베딩(E) -> concat(2C개) -> ReLU(H) -> softmax(V)."""

    def __init__(self, vocab, C=4, E=32, H=256, seed=0):
        rng = np.random.default_rng(seed)
        f = np.float32
        self.n_in = 2 * C
        self.p = {
            "emb": (rng.standard_normal((vocab, E)) * 0.1).astype(f),
            "W1": (rng.standard_normal((self.n_in * E, H)) * np.sqrt(2 / (self.n_in * E))).astype(f), "b1": np.zeros(H, f),
            "W2": (rng.standard_normal((H, vocab)) * np.sqrt(1 / H)).astype(f), "b2": np.zeros(vocab, f),
        }

    def forward(self, X):
        p = self.p
        e = p["emb"][X].reshape(len(X), -1)
        h = relu(e @ p["W1"] + p["b1"])
        z = h @ p["W2"] + p["b2"]
        z -= z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return lp, (X, e, h)

    def backward(self, dz, cache):
        p = self.p
        X, e, h = cache
        g = {"W2": h.T @ dz, "b2": dz.sum(0)}
        dh = (dz @ p["W2"].T) * (h > 0)
        g["W1"], g["b1"] = e.T @ dh, dh.sum(0)
        de = (dh @ p["W1"].T).reshape(len(X), self.n_in, -1)
        gemb = np.zeros_like(p["emb"])
        np.add.at(gemb, X.ravel(), de.reshape(-1, de.shape[-1]))
        g["emb"] = gemb
        return g

    def fit(self, X, y, epochs=2, bs=1024, lr=2e-3, seed=0, log=None):
        rng = np.random.default_rng(seed)
        opt = Adam(self.p, lr=lr)
        n = len(X)
        for ep in range(epochs):
            idx = rng.permutation(n); tot = 0.0
            for s in range(0, n, bs):
                b = idx[s:s + bs]
                lp, c = self.forward(X[b])
                tot -= float(lp[np.arange(len(b)), y[b]].sum())
                d = np.exp(lp); d[np.arange(len(b)), y[b]] -= 1
                opt.step(self.backward((d / len(b)).astype(np.float32), c))
            opt.lr *= 0.5
            if log:
                log(f"  charLM epoch {ep + 1}: nll {tot / n:.3f}")
        return self

    def logprob(self, X, y, bs=8192):
        return np.concatenate([self.forward(X[s:s + bs])[0][np.arange(len(X[s:s + bs])), y[s:s + bs]]
                               for s in range(0, len(X), bs)])
