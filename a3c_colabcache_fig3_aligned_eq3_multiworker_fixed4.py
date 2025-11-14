# a3c_colabcache_fig3_aligned_eq3_multiworker_FIXED.py
# ColabCache (Fig.3 + Alg.2) — A3C-style, Eq.(2)&(3) priority, LPS eviction
# Robust to shapes; no deprecated TF1 calls; safe policy; clear logging.

import os, math, collections, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

# ---------------- Config -------------------
CSV_PATH = "./colabcache_chunks_24h_alpha1p3_with_bs.csv"
SECONDS_PER_CHUNK = 4.0
K_WINDOW = 15                   # 15*4s = 60s
EDGE_BASE_DELAY = 0.05
BACK_BASE_DELAY = 0.20

GAMMA = 0.99
T_MAX = 20
ENTROPY_BETA = 0.01
CRITIC_COEF = 0.5
MAX_GRAD_NORM = 0.5

EPOCHS =8                 # برای تست سریع؛ اگر خواستی زیادش کن (مثلاً 400)
LR_ACTOR_0 = 3e-4
LR_CRITIC_0 = 1e-3
LAMBDA_A = 0.90
LAMBDA_C = 0.95

CACHE_MB = 512
CACHE_BYTES = CACHE_MB * 1024 * 1024

PHI = dict(q=1.0, jitter=0.2, backhaul=0.7, chr=0.8, delta=0.5, rebuffer=0.5)

np.set_printoptions(suppress=True, linewidth=140)

# -------------- Load CSV -------------------
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV not found at {CSV_PATH}")

df = pd.read_csv(CSV_PATH)
req = {'Timestamp','UserID','VideoID','ChunkID','Bitrate','SITE_ID'}
miss = req - set(df.columns)
if miss:
    raise ValueError(f"Missing columns: {miss}")

df = df.sort_values('Timestamp').reset_index(drop=True)
df['slot'] = (df['Timestamp'] // SECONDS_PER_CHUNK).astype(int)
# bitrate-aware segment (cl_ij^l)
df['content_id'] = (df['VideoID'].astype(str)+"_"+df['ChunkID'].astype(str)+"_"+df['Bitrate'].astype(str))
df['chunk_bytes'] = (df['Bitrate']*1000/8.0)*SECONDS_PER_CHUNK

SITE_IDS = sorted(df['SITE_ID'].unique().tolist())
site_to_idx = {sid:i for i,sid in enumerate(SITE_IDS)}
M_BS = len(SITE_IDS)
assert M_BS > 0, "No SITE_ID found in CSV."

print(f"[INIT] M_BS={M_BS} | SITE_IDS(first5)={SITE_IDS[:5]}", flush=True)

# ---- Bandwidth matrix (Eq.3) ----
BANDWIDTH_MAT = np.ones((M_BS, M_BS), dtype=np.float32)
np.fill_diagonal(BANDWIDTH_MAT, 0.0)
RHO = 1.0

# ---------- Precompute maps ----------
def build_count_map_content(d):
    g = d.groupby(['SITE_ID','content_id','slot']).size().rename('cnt').reset_index()
    m = {}
    for (sid,cid), sub in g.groupby(['SITE_ID','content_id']):
        m[(sid,cid)] = dict(zip(sub['slot'].tolist(), sub['cnt'].tolist()))
    return m

def build_count_map_bitrate(d):
    g = d.groupby(['SITE_ID','Bitrate','slot']).size().rename('cnt').reset_index()
    m = {}
    for (sid,br), sub in g.groupby(['SITE_ID','Bitrate']):
        m[(sid,br)] = dict(zip(sub['slot'].tolist(), sub['cnt'].tolist()))
    return m

def bs_total_in_window(d):
    g = d.groupby(['SITE_ID','slot']).size().rename('cnt').reset_index()
    out = {}
    for sid, sub in g.groupby('SITE_ID'):
        out[sid] = dict(zip(sub['slot'].tolist(), sub['cnt'].tolist()))
    return out

COUNT_CONTENT = build_count_map_content(df)
COUNT_BITRATE = build_count_map_bitrate(df)
BS_SLOT_TOTAL = bs_total_in_window(df)

def seq_counts_for(bs, key_map, key2, slot_now, k):
    d = key_map.get((bs, key2), {})
    return [float(d.get(s,0)) for s in range(slot_now-k, slot_now)]

# φ (Eq.2)
def phi_for(bs_sid, content_id, slot_now):
    r = sum(seq_counts_for(bs_sid, COUNT_CONTENT, content_id, slot_now, K_WINDOW))
    denom = sum([BS_SLOT_TOTAL.get(bs_sid,{}).get(s,0) for s in range(slot_now-K_WINDOW, slot_now)])
    if denom <= 0: return 0.0
    return float(r/denom)

# Priority (Eq.3)
def priority_score(bs_sid, content_id, slot_now):
    m = site_to_idx[bs_sid]
    phi_m = phi_for(bs_sid, content_id, slot_now)
    neigh = 0.0
    for z_idx, z_sid in enumerate(SITE_IDS):
        if z_idx == m: continue
        phi_z = phi_for(z_sid, content_id, slot_now)
        neigh += phi_z * (BANDWIDTH_MAT[m, z_idx] / max(1e-8, RHO))
    return float(phi_m + neigh)

def make_F_seq(content_id, slot_now):
    arr = [seq_counts_for(sid, COUNT_CONTENT, content_id, slot_now, K_WINDOW) for sid in SITE_IDS]
    return np.array(arr, dtype=np.float32)[..., None]   # (M, K, 1)

def make_FQ_seq(bitrate, slot_now):
    arr = [seq_counts_for(sid, COUNT_BITRATE, bitrate, slot_now, K_WINDOW) for sid in SITE_IDS]
    return np.array(arr, dtype=np.float32)[..., None]

def P_vector(content_id, slot_now):
    P = np.array([priority_score(sid, content_id, slot_now) for sid in SITE_IDS], dtype=np.float32)
    if P.max() > P.min():
        P = (P - P.min()) / (P.max() - P.min() + 1e-8)
    return P

# --------------- Env -----------------------
class ColabCacheEnv:
    def __init__(self, df_subset):
        self.df = df_subset.reset_index(drop=True)
        self.N = len(self.df)
        self.idx = 0
        self.caches = [dict() for _ in range(M_BS)]
        self.used_bytes = np.zeros(M_BS, dtype=np.float64)
        self.user_buffer = collections.defaultdict(float)
        self.user_last_delta = collections.defaultdict(float)
        self.total_req = self.hits = self.neigh_hits = 0
        self.edge_bytes_total = self.backhaul_bytes_total = 0.0
        self.bs_backhaul_bytes_win = np.zeros(M_BS, dtype=np.float64)
        self.bs_edge_bytes_win = np.zeros(M_BS, dtype=np.float64)
        self.b_back = np.ones(M_BS, dtype=np.float32)
        self.b_edge = np.ones(M_BS, dtype=np.float32)

    def reset(self):
        self.idx = 0
        self.caches = [dict() for _ in range(M_BS)]
        self.used_bytes[:] = 0
        self.user_buffer.clear()
        self.user_last_delta.clear()
        self.total_req = self.hits = self.neigh_hits = 0
        self.edge_bytes_total = self.backhaul_bytes_total = 0.0
        self.bs_backhaul_bytes_win[:] = 0.0
        self.bs_edge_bytes_win[:] = 0.0
        return self._build_state()

    def _current_LPS(self, bs_index, slot_now):
        if not self.caches[bs_index]:
            return 0.0
        bs_sid = SITE_IDS[bs_index]
        vals = [priority_score(bs_sid, key, slot_now) for key in self.caches[bs_index].keys()]
        return float(min(vals)) if vals else 0.0

    def _build_state(self):
        row = self.df.iloc[self.idx]
        slot_now = int(row['slot'])
        cid = row['content_id']; br = int(row['Bitrate'])

        F_seq  = make_F_seq(cid, slot_now)
        FQ_seq = make_FQ_seq(br, slot_now)

        X = np.array([1.0 if (cid in self.caches[j]) else 0.0 for j in range(M_BS)], dtype=np.float32)
        S_free = np.clip((CACHE_BYTES - self.used_bytes)/CACHE_BYTES, 0, 1).astype(np.float32)
        P = P_vector(cid, slot_now).astype(np.float32)

        norm_bytes = (1850*1000/8.0)*SECONDS_PER_CHUNK
        back_tr = (self.bs_backhaul_bytes_win / max(1.0, norm_bytes)).astype(np.float32)
        edge_tr = (self.bs_edge_bytes_win / max(1.0, norm_bytes)).astype(np.float32)

        LPS = np.array([self._current_LPS(i, slot_now) for i in range(M_BS)], dtype=np.float32)
        if LPS.max() > LPS.min():
            LPS = (LPS - LPS.min())/(LPS.max()-LPS.min()+1e-8)

        chr_inst = (self.hits + self.neigh_hits)/max(1, self.total_req)
        chunk_norm = float(float(row['chunk_bytes'])/norm_bytes)

        other_vec = np.concatenate([
            self.b_back, back_tr, self.b_edge, edge_tr, S_free, P, X, LPS,
            np.array([0.0, chunk_norm, 0.0, chr_inst], dtype=np.float32)
        ]).astype(np.float32)

        # اشکال ابعاد ورودی‌ها را همین‌جا تضمین می‌کنیم:
        assert F_seq.ndim==3 and F_seq.shape[0]==M_BS and F_seq.shape[2]==1, f"Bad F_seq shape {F_seq.shape}"
        assert FQ_seq.ndim==3 and FQ_seq.shape[0]==M_BS and FQ_seq.shape[2]==1, f"Bad FQ_seq shape {FQ_seq.shape}"
        return F_seq, FQ_seq, other_vec

    def _update_windows(self, served_from, m, size_bytes):
        decay = 1.0 - (1.0/max(1, K_WINDOW))
        self.bs_backhaul_bytes_win *= decay
        self.bs_edge_bytes_win *= decay
        if served_from=='cs': self.bs_backhaul_bytes_win[m] += size_bytes
        elif served_from=='neighbor': self.bs_edge_bytes_win[m] += size_bytes

    def step(self, action):
        row = self.df.iloc[self.idx]
        slot_now = int(row['slot'])
        user = int(row['UserID'])
        m_sid = int(row['SITE_ID']); m = site_to_idx[m_sid]
        cid = row['content_id']; br = int(row['Bitrate'])
        size_bytes = float(row['chunk_bytes'])

        self.total_req += 1
        served_from = 'cs'; delta = 0.0

        if cid in self.caches[m]:
            served_from='local'; delta=0.0; self.hits+=1
        else:
            neigh_idx=None
            for j in range(M_BS):
                if j==m: continue
                if cid in self.caches[j]: neigh_idx=j; break
            if neigh_idx is not None:
                served_from='neighbor'; delta=EDGE_BASE_DELAY
                self.neigh_hits+=1; self.edge_bytes_total += size_bytes
            else:
                served_from='cs'; delta=BACK_BASE_DELAY
                self.backhaul_bytes_total += size_bytes

        self._update_windows(served_from, m, size_bytes)

        last_buf = self.user_buffer[user]
        rebuf = max(0.0, delta - last_buf)
        self.user_buffer[user] = max(0.0, last_buf - SECONDS_PER_CHUNK) + (SECONDS_PER_CHUNK - rebuf)

        prev_delta = self.user_last_delta[user]
        jitter = abs(delta - prev_delta)
        self.user_last_delta[user] = delta

        chr_inst = (self.hits + self.neigh_hits)/max(1, self.total_req)
        q = math.log10(max(1, br)) / math.log10(1850)
        backhaul_norm = (size_bytes/925000.0) if served_from=='cs' else 0.0

        reward = (PHI['q']*q - PHI['jitter']*jitter - PHI['backhaul']*backhaul_norm
                  + PHI['chr']*chr_inst - PHI['delta']*delta - PHI['rebuffer']*rebuf)

        # Admission/Eviction (Alg.2, LPS)
        if action != M_BS:
            o = int(action)
            new_ps = priority_score(SITE_IDS[o], cid, slot_now)

            def current_LPS_and_key(j):
                if not self.caches[j]: return (0.0, None)
                min_key=None; min_val=float('inf')
                for key in list(self.caches[j].keys()):
                    ps = priority_score(SITE_IDS[j], key, slot_now)
                    if ps < min_val: min_val=ps; min_key=key
                return (min_val, min_key)

            while (CACHE_BYTES - self.used_bytes[o]) < size_bytes:
                LPS_o, evict_key = current_LPS_and_key(o)
                if evict_key is None or new_ps <= LPS_o: break
                self.used_bytes[o] -= self.caches[o][evict_key]
                del self.caches[o][evict_key]

            if (CACHE_BYTES - self.used_bytes[o]) >= size_bytes:
                self.caches[o][cid] = size_bytes
                self.used_bytes[o] += size_bytes

        self.idx += 1
        done = (self.idx >= self.N)
        next_state = self._build_state() if not done else None
        info = dict(served_from=served_from, delta=delta, rebuffer=rebuf,
                    jitter=jitter, chr_inst=chr_inst,
                    backhaul_bytes=self.backhaul_bytes_total, edge_bytes=self.edge_bytes_total)
        return next_state, reward, done, info

# --------------- Networks -------------------
def build_actor(m_bs, k_window, other_dim):
    F_in  = Input(shape=(m_bs, k_window, 1), name="F_seq")
    FQ_in = Input(shape=(m_bs, k_window, 1), name="FQ_seq")
    O_in  = Input(shape=(other_dim,), name="Other")

    td_lstm_F  = layers.TimeDistributed(layers.LSTM(32))(F_in)
    td_lstm_FQ = layers.TimeDistributed(layers.LSTM(32))(FQ_in)

    F_feat  = layers.Dense(32, activation="relu")(td_lstm_F)
    FQ_feat = layers.Dense(32, activation="relu")(td_lstm_FQ)

    F_flat  = layers.Flatten()(F_feat)
    FQ_flat = layers.Flatten()(FQ_feat)

    O_fc = layers.Dense(256, activation="relu")(O_in)
    O_fc = layers.Dense(128, activation="relu")(O_fc)

    merged = layers.Concatenate()([F_flat, FQ_flat, O_fc])
    merged = layers.Dense(512, activation="relu")(merged)
    merged = layers.Dense(256, activation="relu")(merged)

    logits = layers.Dense(m_bs + 1, name="actor_logits")(merged)
    pi = layers.Softmax(name="pi")(logits)
    model = Model(inputs=[F_in, FQ_in, O_in], outputs=[pi], name="Actor")
    return model

def build_critic(m_bs, k_window, other_dim):
    F_in  = Input(shape=(m_bs, k_window, 1), name="F_seq")
    FQ_in = Input(shape=(m_bs, k_window, 1), name="FQ_seq")
    O_in  = Input(shape=(other_dim,), name="Other")
    PI_in = Input(shape=(m_bs + 1,), name="Pi_from_actor")

    td_lstm_F  = layers.TimeDistributed(layers.LSTM(32))(F_in)
    td_lstm_FQ = layers.TimeDistributed(layers.LSTM(32))(FQ_in)

    F_feat  = layers.Dense(32, activation="relu")(td_lstm_F)
    FQ_feat = layers.Dense(32, activation="relu")(td_lstm_FQ)

    F_flat  = layers.Flatten()(F_feat)
    FQ_flat = layers.Flatten()(FQ_feat)

    O_fc = layers.Dense(256, activation="relu")(O_in)
    O_fc = layers.Dense(128, activation="relu")(O_fc)

    merged = layers.Concatenate()([F_flat, FQ_flat, O_fc, PI_in])
    merged = layers.Dense(512, activation="relu")(merged)
    merged = layers.Dense(256, activation="relu")(merged)

    V  = layers.Dense(1, name="V")(merged)
    model = Model(inputs=[F_in, FQ_in, O_in, PI_in], outputs=[V], name="Critic")
    return model

# ------------- Utils ------------------------
def nstep_returns(rews, last_V, gamma):
    R = last_V; out=[]
    for r in reversed(rews):
        R = r + gamma*R
        out.append(R)
    return np.array(list(reversed(out)), dtype=np.float32)

def normalize(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float32)
    if x.size <= 1: 
        return np.zeros_like(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + eps)

def _policy_to_vector(pi_out):
    # Normalize/clip + fallback to uniform if needed
    if isinstance(pi_out,(list,tuple)):
        pi_out = pi_out[0]
    arr = pi_out.numpy() if tf.is_tensor(pi_out) else np.asarray(pi_out)
    arr = np.array(arr, dtype=np.float64)
    if arr.ndim == 1:
        vec = arr
    elif arr.ndim == 2:
        vec = arr[0] if arr.shape[0] == 1 else (arr[:,0] if arr.shape[1]==1 else arr[0])
    else:
        vec = arr.reshape(-1)
    if vec.size < (M_BS+1):
        # fallback: uniform
        vec = np.ones(M_BS+1, dtype=np.float64) / (M_BS+1)
    vec = np.clip(vec, 1e-12, 1.0)
    s = float(vec.sum())
    if not np.isfinite(s) or s <= 0:
        vec = np.ones(M_BS+1, dtype=np.float64) / (M_BS+1)
        s = 1.0
    vec = (vec / s).astype(np.float32)
    return vec

# -------- Episode run (robust batching) -----
def run_one_episode(env, actor, critic, actor_opt, critic_opt):
    F_seq, FQ_seq, other_vec = env.reset()
    ep_return = 0.0
    traj_F, traj_FQ, traj_O = [], [], []
    traj_act, traj_rew, traj_pi = [], [], []

    steps = 0
    while True:
        F_in  = np.expand_dims(F_seq, 0).astype(np.float32)
        FQ_in = np.expand_dims(FQ_seq, 0).astype(np.float32)
        O_in  = np.expand_dims(other_vec, 0).astype(np.float32)

        pi_raw = actor([F_in, FQ_in, O_in], training=False)
        pi_vec = _policy_to_vector(pi_raw)
        action = int(np.random.choice(M_BS+1, p=pi_vec))

        next_state, reward, done, info = env.step(action)
        ep_return += reward

        traj_F.append(F_seq); traj_FQ.append(FQ_seq); traj_O.append(other_vec)
        traj_act.append(action); traj_rew.append(reward); traj_pi.append(pi_vec)

        steps += 1
        if steps % 20000 == 0:
            # لاگ میانی برای اطمینان از اجرا
            print(f"  ...progress: {steps} steps | CHR={info.get('chr_inst',0):.3f} | BH(MB)={info.get('backhaul_bytes',0)/1e6:.1f}", flush=True)

        if (len(traj_rew) == T_MAX) or done:
            if not done:
                nF,nFQ,nO = next_state
                nF_i=np.expand_dims(nF,0).astype(np.float32)
                nFQ_i=np.expand_dims(nFQ,0).astype(np.float32)
                nO_i=np.expand_dims(nO,0).astype(np.float32)
                nPI = _policy_to_vector(actor([nF_i,nFQ_i,nO_i], training=False))[None,:].astype(np.float32)
                lastV=float(critic([nF_i,nFQ_i,nO_i,nPI], training=False).numpy()[0,0])
            else:
                lastV=0.0

            rets = nstep_returns(traj_rew, lastV, GAMMA)

            F_batch  = np.stack(traj_F,  axis=0).astype(np.float32)
            FQ_batch = np.stack(traj_FQ, axis=0).astype(np.float32)
            O_batch  = np.stack(traj_O,  axis=0).astype(np.float32)
            A_batch  = np.array(traj_act, dtype=np.int32)
            PI_batch = np.stack(traj_pi, axis=0).astype(np.float32)

            # critic forward (for adv)
            V_batch = critic([F_batch, FQ_batch, O_batch, PI_batch], training=False).numpy().squeeze(-1).astype(np.float32)
            adv = rets - V_batch
            adv_norm = normalize(adv)

            with tf.GradientTape() as tape_a, tf.GradientTape() as tape_c:
                pi_tmp = actor([F_batch, FQ_batch, O_batch], training=True)
                if isinstance(pi_tmp,(list,tuple)): pi_tmp = pi_tmp[0]
                pi_out = tf.convert_to_tensor(pi_tmp, dtype=tf.float32)
                pi_out = tf.reshape(pi_out, (-1, M_BS+1))

                actions_tf = tf.convert_to_tensor(A_batch, dtype=tf.int32)
                actions_tf = tf.reshape(actions_tf, (tf.shape(pi_out)[0],))

                idx = tf.stack([tf.range(tf.shape(pi_out)[0], dtype=tf.int32), actions_tf], axis=1)
                logp = tf.math.log(tf.gather_nd(pi_out, idx) + 1e-8)
                entropy = -tf.reduce_sum(pi_out * tf.math.log(pi_out + 1e-8), axis=1)

                V_pred = critic([F_batch, FQ_batch, O_batch, pi_out], training=True)
                V_pred = tf.squeeze(V_pred, axis=-1)

                actor_loss  = -tf.reduce_mean(logp * adv_norm + ENTROPY_BETA * entropy)
                critic_loss = tf.reduce_mean(tf.square(tf.convert_to_tensor(rets) - V_pred)) * CRITIC_COEF
                total_loss  = actor_loss + critic_loss

            g_a = tape_a.gradient(total_loss, actor.trainable_variables)
            g_c = tape_c.gradient(total_loss, critic.trainable_variables)
            g_a = [tf.clip_by_norm(g, MAX_GRAD_NORM) if g is not None else None for g in g_a]
            g_c = [tf.clip_by_norm(g, MAX_GRAD_NORM) if g is not None else None for g in g_c]
            actor_opt.apply_gradients(zip(g_a, actor.trainable_variables))
            critic_opt.apply_gradients(zip(g_c, critic.trainable_variables))

            # clear traj
            traj_F.clear(); traj_FQ.clear(); traj_O.clear()
            traj_act.clear(); traj_rew.clear(); traj_pi.clear()

        if done:
            break
        F_seq, FQ_seq, other_vec = next_state

    return ep_return, info.get('chr_inst',0.0), info.get('backhaul_bytes',0)/1e9

# ------------------- Main -------------------
def main():
    print("[RUN] building environments...", flush=True)
    envs = [ColabCacheEnv(df[df['SITE_ID']==sid]) for sid in SITE_IDS]

    F_seq, FQ_seq, other_vec = envs[0].reset()
    OTHER_DIM = other_vec.shape[0]

    actor  = build_actor(M_BS, K_WINDOW, OTHER_DIM)
    critic = build_critic(M_BS, K_WINDOW, OTHER_DIM)
    actor_opt  = tf.keras.optimizers.Adam(LR_ACTOR_0)
    critic_opt = tf.keras.optimizers.Adam(LR_CRITIC_0)

    print("[RUN] training starts...", flush=True)
    for ep in range(1, EPOCHS+1):
        actor_opt.learning_rate.assign(LR_ACTOR_0 * (LAMBDA_A ** (ep-1)))
        critic_opt.learning_rate.assign(LR_CRITIC_0 * (LAMBDA_C ** (ep-1)))

        ep_returns=[]; ep_chrs=[]; ep_bh=[]
        for env in envs:
            ret, chr_ep, bh = run_one_episode(env, actor, critic, actor_opt, critic_opt)
            ep_returns.append(ret); ep_chrs.append(chr_ep); ep_bh.append(bh)

        print(f"[Epoch {ep:03d}] return(mean)={np.mean(ep_returns):8.2f}"
              f" | CHR(mean)={np.mean(ep_chrs):.3f}"
              f" | Backhaul(GB mean)={np.mean(ep_bh):.2f}"
              f" | lr_a={actor_opt.learning_rate.numpy():.2e}"
              f" | lr_c={critic_opt.learning_rate.numpy():.2e}", flush=True)

    print("\n[Done] Training finished.", flush=True)

if __name__ == "__main__":
    main()
