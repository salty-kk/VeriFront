"""Scripted model responses for offline tests of the full pipeline. Test-only: these never produce results."""
import json

GOOD_NT07 = '''```python
import json, os, numpy as np, pandas as pd
d = pd.read_csv('NT07_statecrime.csv', encoding='utf-8-sig')
X = np.c_[np.ones(len(d)), d[['poverty','hs_grad','single','urban']].to_numpy(float)]; y = d.violent.to_numpy(float)
b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b; k = X.shape[1]
XtXi = np.linalg.inv(X.T @ X); h = np.einsum('ij,jk,ik->i', X, XtXi, X)
se = np.sqrt(np.diag(XtXi @ (X.T * (r/(1-h))**2) @ X @ XtXi))
cook = r**2/(k*(r@r)/(len(y)-k))*h/(1-h)**2
os.makedirs('pred_results', exist_ok=True)
json.dump(dict(n=len(y), primary=b[1], se=se[1], aux=cook.max(), fit=1-r@r/((y-y.mean())@(y-y.mean()))), open('pred_results/result.json','w'))
print('WROTE result')
```'''
BAD_NT07 = GOOD_NT07.replace("se = np.sqrt", "se = 0.5*np.sqrt")       # wrong standard error


def responder(state):
    """state: dict with switches; returns a function messages -> text."""
    def f(messages):
        last = messages[-1]['content']
        if 'Propose two analysis routes' in last:
            return json.dumps(dict(primary='OLS with HC3', alternative='OLS conventional'))
        if 'select the one' in last:
            return json.dumps(dict(choice='primary', route='OLS violent on poverty, hs_grad, single, urban; HC3 SE'))
        if 'You are a checker' in last:
            state['checks'] = state.get('checks', 0) + 1
            flag = state.get('flag_first', False) and state['checks'] == 1
            return json.dumps(dict(flag=flag, findings=['standard error is not HC3'] if flag else []))
        if 'Final structural gate' in last:
            return 'PASS'
        if 'most likely to make the final acceptance check fail' in last:
            return '1. HC3 vs HC1 standard errors.'
        if 'WROTE result' in last and 'Checker findings' not in messages[1]['content']:
            return 'FINAL'
        if 'Checker findings' in messages[1]['content']:
            return 'FINAL' if last.count('WROTE') and state.get('repaired') else (state.__setitem__('repaired', True) or GOOD_NT07)
        if 'data delegate' in last:
            return "```python\nimport pandas as pd\nd=pd.read_csv('NT07_statecrime.csv',encoding='utf-8-sig'); print(d.shape, d.isna().sum().sum())\n```"
        return state.get('code', GOOD_NT07)
    return f
