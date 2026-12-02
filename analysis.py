"""
复现《知乎的「一边倒」，是理性筛出来的，还是立场投出来的？》中的全部统计。
只依赖 data/ 下的公开文件。用法：
    pip install pandas numpy statsmodels
    python analysis.py            # 全部分析（含 1000 次自助法，约数分钟）
    python analysis.py --fast     # 跳过自助法置信区间
结果写入 outputs/，并在终端打印摘要。
"""
import sys, os
import numpy as np, pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data'); O = os.path.join(HERE, 'outputs'); os.makedirs(O, exist_ok=True)
FAST = '--fast' in sys.argv
G = ['铁粉', '活跃中间', '批评派', '路人/低信息']
CONTRO = ['本体争议', '外部争议']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

def save(df, name):
    df.to_csv(os.path.join(O, name), encoding='utf-8-sig')

def head(t):
    print('\n' + '=' * 8, t, '=' * 8)

# ---------------------------------------------------------------- 读入
Q = pd.read_csv(os.path.join(D, 'questions.csv'), dtype=str)
A = pd.read_csv(os.path.join(D, 'answers.csv'), dtype={'question_id': str})
V = pd.read_csv(os.path.join(D, 'votes.csv.gz'))
A = A.merge(Q[['question_id', 'event_cluster', 'cat']], on='question_id')
for c in ['guaiku', 'conspir', 'careful', 'manual_excerpt']:
    A[c] = A[c].astype(str).str.lower().isin(['true', '1', '1.0'])
V = V.merge(A[['aid', 'question_id', 'event_cluster', 'cat', 'side2']], on='aid')
print(f'题目 {len(Q)}｜回答 {len(A)}｜点赞 {len(V)}｜点赞者 {V.uid.nunique()}')

# ---------------------------------------------------------------- 1. 用户分组（留一事件）
D2 = V[V.side2.isin(['护米', '批米'])].copy(); D2['pro'] = (D2.side2 == '护米').astype(int)
UE = D2.groupby(['uid', 'event_cluster']).agg(n=('pro', 'size'), pro=('pro', 'sum')).reset_index()
UT = UE.groupby('uid').agg(n=('n', 'sum'), pro=('pro', 'sum'), ne=('event_cluster', 'nunique'))
uq = V[['uid', 'question_id', 'event_cluster', 'cat']].drop_duplicates(['uid', 'question_id'])
uq = uq.merge(UE, on=['uid', 'event_cluster'], how='left').fillna({'n': 0, 'pro': 0})
uq = uq.merge(UT.add_prefix('T'), left_on='uid', right_index=True, how='left').fillna({'Tn': 0, 'Tpro': 0, 'Tne': 0})
on = uq.Tn - uq.n; opro = uq.Tpro - uq.pro; one = uq.Tne - (uq.n > 0).astype(int)
act = (on >= 5) & (one >= 3); share = opro / on.replace(0, np.nan)
uq['grp'] = np.select([act & (on - opro == 0), act & (share <= 0.5), act], ['铁粉', '批评派', '活跃中间'], '路人/低信息')
# 全样本分组（仅用于描述性统计）
act_g = (UT['n'] >= 5) & (UT['ne'] >= 3); s_g = UT['pro'] / UT['n']
UT['grp'] = np.select([act_g & (UT['n'] - UT['pro'] == 0), act_g & (s_g <= 0.5), act_g], ['铁粉', '批评派', '活跃中间'], '路人/低信息')
UT = UT.reindex(V.uid.unique()).fillna({'grp': '路人/低信息'})
head('用户分组（全样本）')
g_users = UT.grp.value_counts(); g_votes = V.uid.map(UT.grp).value_counts(normalize=True)
t = pd.DataFrame({'人数': g_users, '占点赞者': (g_users / g_users.sum()).round(3), '占点赞': g_votes.round(3)}); print(t); save(t, '01_用户分组.csv')

# 每条回答按组计数（留一事件分组）
Vg = V.merge(uq[['uid', 'question_id', 'grp']], on=['uid', 'question_id'])
L = Vg.groupby(['aid', 'grp']).size().unstack(fill_value=0).reindex(columns=G, fill_value=0)
A = A.set_index('aid').join(L).fillna({g: 0 for g in G}).reset_index()
N = uq.groupby(['question_id', 'grp']).size().unstack(fill_value=0)

def mh_rr(S, mask, g, ref='路人/低信息'):
    """按题分层的 Mantel-Haenszel 相对偏好：同一题内 g 组与 ref 组对 mask 类回答的点赞份额之比。"""
    num = den = 0.0
    for _, s in S.groupby('_q'):
        tg, tr = s[g].sum(), s[ref].sum(); T = tg + tr
        if T == 0: continue
        c = s[mask.loc[s.index]]
        num += c[g].sum() * tr / T; den += c[ref].sum() * tg / T
    return num / den if den else np.nan

A['_q'] = A.question_id

# ---------------------------------------------------------------- 2. 问题1：立场 × 质量
head('问题1：各组对“立场×质量”的相对偏好（RR，对照=路人）')
A['qs'] = A.side2.where(A.side2.isin(['护米', '批米']), '中性/混合') + '｜' + A.quality.str[:1]
for scope in ['全部(不含同人)', '本体内容', '本体争议', '外部争议']:
    S = A[A.cat != '同人/创作者'] if scope.startswith('全部') else A[A.cat == scope]
    rows = []
    for k, sub in S.groupby('qs'):
        r = {'cell': k, '回答数': len(sub)}
        for g in G:
            den = sum(N.loc[q, g] * n for q, n in sub.groupby('question_id').size().items() if q in N.index)
            r[g + '_每百人每条赞'] = 100 * sub[g].sum() / den if den else np.nan
        m = S.qs == k
        r['RR_铁粉/路人'] = mh_rr(S, m, '铁粉'); r['RR_批评派/路人'] = mh_rr(S, m, '批评派')
        rows.append(r)
    t = pd.DataFrame(rows).set_index('cell').round(2); print('--', scope); print(t); save(t, f'02_问题1_{scope}.csv')

# ---------------------------------------------------------------- 3. 问题2：受众重叠与立场一致性
head('问题2：三类题的受众重叠')
V3 = V[V.cat != '同人/创作者']; cats = ['本体内容', '本体争议', '外部争议']
U = V3.groupby(['uid', 'cat']).size().unstack(fill_value=0)[cats]; act3 = U > 0
for a in cats:
    print(a, '点赞者', act3[a].sum(), {b: round((act3[a] & act3[b]).sum() / act3[a].sum(), 3) for b in cats if b != a})
all3 = act3.all(axis=1)
print('三类都点过赞:', all3.sum(), '占用户', round(all3.mean(), 3), '占全部赞', round(U[all3].sum().sum() / U.sum().sum(), 3))
for c in cats:
    print(f'  {c}: 来自三类全参与者 {U.loc[all3, c].sum() / U[c].sum():.3f}｜来自只在此类出现者 {U.loc[act3.sum(axis=1).eq(1) & act3[c], c].sum() / U[c].sum():.3f}')

Dd = V3[V3.side2.isin(['护米', '批米'])].copy(); Dd['pro'] = (Dd.side2 == '护米').astype(int)
Dd['exp'] = Dd.question_id.map(Dd.groupby('question_id').pro.mean())

def cross(src_cats, dst_cats, label):
    s = Dd[Dd.cat.isin(src_cats)].groupby('uid').agg(n=('pro', 'size'), share=('pro', 'mean'))
    s['t'] = np.select([(s.n >= 3) & (s.share <= 0.34), (s.n >= 3) & (s.share >= 0.99), s.n >= 3], ['批评者', '纯护米', '混合'], '信息不足')
    d = Dd[Dd.cat.isin(dst_cats)].merge(s[['t']], left_on='uid', right_index=True, how='left').fillna({'t': '未参与来源类'})
    r = d.groupby('t').agg(人数=('uid', 'nunique'), 点赞=('pro', 'size'), 护米份额=('pro', 'mean'), 基线=('exp', 'mean'))
    r['超额'] = r.护米份额 - r.基线; print('--', label); print(r.round(3)); save(r, f'03_问题2_{label}.csv')
cross(CONTRO, ['本体内容'], '争议中的类型→本体内容')
cross(['本体内容'], CONTRO, '内容中的类型→争议题')
t = Vg[Vg.cat != '同人/创作者'].groupby(['cat', 'grp']).size().unstack(); t = t.div(t.sum(axis=1), axis=0).round(3)
print('-- 各类题点赞来源构成'); print(t); save(t, '03_问题2_点赞来源.csv')
dg = Vg[Vg.side2.isin(['护米', '批米']) & (Vg.cat != '同人/创作者')].assign(pro=lambda d: (d.side2 == '护米').astype(int))
t = dg.groupby(['cat', 'grp']).pro.mean().unstack().round(3)
t['回答供给护米份额'] = A[A.side2.isin(['护米', '批米'])].groupby('cat').side2.apply(lambda s: (s == '护米').mean()).round(3)
print('-- 各组明确方向赞中的护米份额'); print(t); save(t, '03_问题2_各组护米份额.csv')

# ---------------------------------------------------------------- 4. 问题3：拐库/水军论/扣帽
head('问题3：护米回答的表达方式、点赞与前排')
P_ = lambda c: A[c].eq('PRESENT')
A['rtype'] = np.select([A.guaiku, A.conspir, P_('outgroup'), A.quality.str.startswith('高')],
                       ['拐库/拐对家', '其他水军/动机论', '扣帽(群体标签)', '有据论证'], '其他')
A['lv'] = np.log1p(A.voteup); A['tl'] = np.log1p(A.text_length.fillna(0))
A['rank'] = A.groupby('question_id').voteup.rank(ascending=False, method='first')

def fe_ols(sub, key, ref):
    X_ = pd.get_dummies(sub[[key, 'question_id']].astype(str), drop_first=False).astype(float)
    X_ = X_.drop(columns=[f'{key}_{ref}', X_.filter(like='question_id_').columns[0]]); X_['tl'] = sub.tl.values
    X_ = sm.add_constant(X_.set_index(sub.index))
    m = sm.OLS(sub.lv, X_).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(sub.question_id)[0]})
    cols = X_.filter(like=f'{key}_').columns; ci = m.conf_int().loc[cols]
    return pd.DataFrame({'点赞倍数': np.exp(m.params[cols].values), '下限': np.exp(ci[0].values), '上限': np.exp(ci[1].values), 'p': m.pvalues[cols].values},
                        index=[c[len(key) + 1:] for c in cols]).round(3)

for scope, cs in [('争议题', CONTRO), ('本体内容', ['本体内容'])]:
    S = A[A.cat.isin(cs)].copy()
    S['k'] = np.where(S.side2 == '护米', '护米:' + S.rtype, '非护米:' + S.side2)
    t = S.groupby('k')[G].sum(); t = t.div(t.sum(axis=1), axis=0).round(3)
    t['RR铁粉/路人'] = pd.Series({k: mh_rr(S, S.k == k, '铁粉') for k in S.k.unique()}).round(2)
    t['n'] = S.groupby('k').size(); t['中位赞'] = S.groupby('k').voteup.median()
    top = S[S['rank'] <= 10]; t['前10席位'] = top.groupby('k').size(); t = t.fillna(0)
    print(f'-- {scope}（前10共 {len(top)} 席）'); print(t); save(t, f'04_问题3_{scope}_类型.csv')
    pm = S[S.side2 == '护米']
    r = fe_ols(pm, 'rtype', '有据论证'); print('护米内部，题内相对“有据论证”的点赞倍数（控制篇幅）'); print(r); save(r, f'04_问题3_{scope}_回归.csv')
    q = S[S.side2.isin(['护米', '批米'])].assign(qq=lambda d: np.where(d.side2 == '护米', '护', '批') + d.quality.str[:1])
    t = pd.crosstab(q.side2, q.quality, normalize='index').round(3); print('质量分布'); print(t); save(t, f'04_问题3_{scope}_质量分布.csv')

fs = A[A.question_id.str.startswith('local')]
head('番鼠二审题（人工标注）')
top20 = fs.nlargest(20, 'voteup')
for name, m, mx in [('越界拐库', fs.guaiku, fs.guaiku & ~fs.careful), ('谨慎区分判决', fs.careful, fs.careful & ~fs.guaiku)]:
    src = fs.loc[mx, G].sum()
    print(f'{name}: {m.sum()} 条，中位赞 {fs[m].voteup.median()}，赞数前20中 {m.loc[top20.index].sum()} 条；'
          f'赞来源（排除两者兼有的 {(fs.guaiku & fs.careful).sum()} 条）：铁粉+活跃中间 {(src["铁粉"] + src["活跃中间"]) / src.sum():.3f}，路人 {src["路人/低信息"] / src.sum():.3f}')

# ---------------------------------------------------------------- 5. 问题4：补充
head('问题4：只按部分人群的赞重新排序后的前10构成')
for scope, cs in [('争议题', CONTRO), ('本体内容', ['本体内容'])]:
    S = A[A.cat.isin(cs)].copy(); S['全体'] = S[G].sum(axis=1); S['去掉铁粉'] = S['全体'] - S['铁粉']; S['只用路人'] = S['路人/低信息']
    rows = {}
    for col in ['voteup', '去掉铁粉', '只用路人']:
        r = S.groupby('question_id')[col].rank(ascending=False, method='first')
        rows[col] = S[r <= 10].side2.value_counts()
    t = pd.DataFrame(rows).fillna(0).astype(int); print('--', scope); print(t); save(t, f'05_问题4_{scope}_重排前10.csv')

head('问题4：“看似理性”——题内相对“护米|无论证”的点赞倍数')
for scope, cs in [('争议题', CONTRO), ('本体内容', ['本体内容'])]:
    sub = A[A.cat.isin(cs) & A.side2.isin(['护米', '批米'])].dropna(subset=['seemingly']).copy()
    sub['k'] = sub.side2 + '|' + sub.seemingly
    r = fe_ols(sub, 'k', '护米|无论证'); r['条数'] = sub.k.value_counts().reindex(r.index); print('--', scope); print(r); save(r, f'05_问题4_{scope}_看似理性.csv')

head('问题4：答主在点赞网络中的身份（全样本分组）')
for scope, cs in [('争议题', CONTRO), ('本体内容', ['本体内容'])]:
    sub = A[A.cat.isin(cs) & A.side2.isin(['护米', '批米'])]
    t = pd.crosstab(sub.side2 + '｜' + sub.quality.str[:1], sub.author_grp, normalize='index').round(3)
    print('--', scope); print(t); save(t, f'05_问题4_{scope}_答主身份.csv')

# ---------------------------------------------------------------- 6. 自助法置信区间
if not FAST:
    head('按题整体重抽样的 95% 置信区间（1000 次）')
    rng = np.random.default_rng(7)
    def boot(S, m1, m2, label, g='铁粉', B=1000):
        S = S.copy(); S['_q'] = S.question_id
        est1, est2 = mh_rr(S, m1, g), mh_rr(S, m2, g)
        by_q = {q: S.index[S.question_id == q] for q in S.question_id.unique()}; qs = list(by_q); res = []
        for _ in range(B):
            pick = rng.choice(qs, len(qs)); idx = np.concatenate([by_q[q] for q in pick])
            Sb = S.loc[idx].copy(); Sb['_q'] = np.repeat([f'{q}#{i}' for i, q in enumerate(pick)], [len(by_q[q]) for q in pick])
            Sb.index = range(len(Sb)); a = mh_rr(Sb, pd.Series(m1.loc[idx].values), g); b = mh_rr(Sb, pd.Series(m2.loc[idx].values), g)
            res.append(a / b)
        lo, hi = np.nanpercentile(res, [2.5, 97.5])
        print(f'{label}: {est1:.2f} / {est2:.2f} = {est1 / est2:.2f}  95%CI[{lo:.2f}, {hi:.2f}]  题数={len(qs)}')
        return {'对比': label, 'RR1': est1, 'RR2': est2, '比值': est1 / est2, '下限': lo, '上限': hi}
    ALL = A[A.cat != '同人/创作者']; C = A[A.cat.isin(CONTRO)]; Bn = A[A.cat == '本体争议']
    lo_ = lambda S, s: (S.side2 == s) & S.quality.str.startswith('低'); hi_ = lambda S, s: (S.side2 == s) & S.quality.str.startswith('高')
    out = [boot(ALL, lo_(ALL, '护米'), hi_(ALL, '批米'), '铁粉：低质护米 vs 高质批米'),
           boot(ALL, lo_(ALL, '批米'), hi_(ALL, '批米'), '铁粉：低质批米 vs 高质批米'),
           boot(Bn, lo_(Bn, '护米'), hi_(Bn, '护米'), '本体争议·铁粉：低质护米 vs 高质护米'),
           boot(C, (C.side2 == '护米') & C.rtype.eq('扣帽(群体标签)'), (C.side2 == '护米') & C.rtype.eq('有据论证'), '争议题·铁粉：扣帽护米 vs 有据护米'),
           boot(C, (C.side2 == '护米') & C.rtype.eq('其他水军/动机论'), (C.side2 == '护米') & C.rtype.eq('有据论证'), '争议题·铁粉：水军动机论护米 vs 有据护米'),
           boot(ALL, lo_(ALL, '批米'), hi_(ALL, '批米'), '批评派：低质批米 vs 高质批米', g='批评派'),
           boot(ALL, lo_(ALL, '护米'), hi_(ALL, '护米'), '批评派：低质护米 vs 高质护米', g='批评派')]
    save(pd.DataFrame(out).round(3).set_index('对比'), '06_自助法置信区间.csv')
print('\n完成，结果在', O)
